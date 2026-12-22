# MAMMA (MPI collections)

![MAMMA: two SMPL-X bodies among the Vicon cameras, and eight camera views](media/datasets/mamma.webp)

*`mamma-eval__dance__250225_WestCoastSwing_Improv22_03675_03676_1` at 1 s: two SMPL-X bodies among the camera frustums
(top); eight of the 32 cameras with the projected keypoints (bottom).*

## Source

- MAMMA (MPI for Intelligent Systems, https://mamma.is.tue.mpg.de): markerless multi-person capture with 16- and
  32-camera IOI rigs and four iPhones. Access needs an MPI account. The six MPI collections (~221 GB, every video HEVC Rext
  4:4:4 CRF 16 at 30 fps) were downloaded 2026-07-27..29 to the raw root (`mamma/`) and verified complete. MammaSyn, the
  synthetic WebDataset part, is in [mamma-syn.md](mamma-syn.md).
- One command, one catalog dataset per family (`--family`): `dataforge.<tier>.mamma-eval` (`mamma_eval_singles`, `_extra`, `_dance`:
  MoSh++ ground truth from Vicon markers), `dataforge.<tier>.mamma-markerless-dance`, `dataforge.<tier>.mamma-markerless-multiple-people` and
  `dataforge.<tier>.mamma-markerless-iphones` (the MAMMA model's own predictions). Identity `mamma-<family>__<path>`: the sequence
  directory under its collection, after the eval set's short name for eval (`mamma-eval__singles__230929_WhiteRabbit_CatchBall_50048_1`,
  `mamma-markerless-iphones__indoors__crossing_arms`).
- Rig `NN` is the sequence's `NN`-th camera in name order (`IOI_01` is rig 1; the iPhones `A001`–`D001` are rigs 1–4), each one
  camera (`cam_00`).
- `property:episode:{collection,sequence,body_source,fit_method,num_people,subjects}`; `property:capture:{fps,clock_source,
  source_num_frames,source_resolution,video_source}`.
- Camera-source metadata: `source_width/height` are the release's native sizes (portrait cameras ship upright). Videos above
  3.2 MP are stored at half size and carry `stored_width/height`: eval Singles 4112×3008 → 2056×1504, the iPhones 3840×2160 →
  1920×1080. **The originals stay in the MAMMA release**; re-download them from MPI if a full-resolution frame is ever needed.
  Every video is re-encoded (`cq` 36, `gop` 60). IOI cameras also carry the lens as `vicon_radial_2` (below).
- Body models (`dataforge-download mamma` fetches them into `--model-root`): the release's reference is SMPL-X with the head bun
  removed ("locked head", 2023). Neutral fits use the locked-head neutral (`pablovela5620/mamma-streaming-data` at `0a961eed`,
  private, sha256 `43d8f3a1…`). The gendered fits (eval Singles) use SMPL-X v1.1 male and female from the public mirror
  `camenduru/SMPLer-X` at `9e5548b7`: they carry a subject template and zero betas, which replace the model's template and leave
  its shape basis unused, the only parts in which the two models differ (`test_a_template_fit_does_not_depend_on_the_model_variant`).
  v1.1 for the fits with betas would be off by up to 11 mm on Extra and 3.5 mm on the predictions (measured 2026-10-10).

## Get the raw data

### Access

Manual, once.

1. Register an account at <https://mamma.is.tue.mpg.de> (MPI login) and accept the terms.
2. Put the login in `~/.secrets.env` on that machine (mode 600): `export MAMMA_USERNAME=...` and `export MAMMA_PASSWORD=...`.
3. Check: the MPI fetch proof under "Get the raw data" (`--fetch-into`) comes back byte-identical.


```bash
# --root defaults to data/raw/mamma in the package; DATAFORGE_RAW_ROOT overrides the raw root.
RAW_ROOT="$HOME/datasets"   # fast storage with room: about 221 GB
pixi run -e dataforge dataforge-download mamma --family eval --root "$RAW_ROOT/mamma"      # models + verify in place
pixi run -e dataforge dataforge-download mamma --family markerless-iphones --root "$RAW_ROOT/mamma" \
    --sequences indoors/crossing_arms --fetch-into /local/scratch                                 # MPI fetch proof
pixi run -e dataforge dataforge-convert mamma --family eval --root "$RAW_ROOT/mamma" --sequences dance/250225_WestCoastSwing_Basic_Whip_03675_03676_1
```

- `download` never re-downloads the release. It fetches the three model files (pinned, sha256-verified) and verifies the
  family in place: every file the converter reads opens and is not empty or an MPI error page, every rig has a video per
  calibrated camera, every markerless sequence has the prediction files its name implies (a couple dance names both dancers'
  ids, a multiple-people capture its head count, the 13 two-person iPhone scenes are listed; a missing `params_00` would
  otherwise renumber everyone after it), and each collection has its manifest's sequence count (22, 12, 18, 123, 34, 42).
  Nothing is written.
- `--fetch-into` with `--sequences` downloads those sequences from the MPI server (`MAMMA_USERNAME`, `MAMMA_PASSWORD` in the
  environment; the account goes in a POST body) and compares every file with the release copy byte for byte. It refuses to run
  without `--sequences`. 2026-10-10: `indoors/crossing_arms` (387 MB, 72 s) and eval Dance `Basic_Whip` (1.5 GB, 370 s) came back
  byte-identical. The server sent Python clients HTML in July 2026, which is why `mamma-download-dataset` uses wget; it no
  longer does.
- The release is read in place and never modified (conversion refuses output below the release root or a protected raw NAS share, `paths.NAS_RAW_ROOTS`); output goes to `DATAFORGE_OUTPUT_ROOT`.

## Raw inventory

Paths are relative to a sequence directory of a collection (`mamma_eval_dance/<sequence>/`,
`mamma_markerless_iphones/indoors/<scene>/`); `<NN>` is the camera number.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `videos_crf16/IOI_<NN>.mp4`, `videos/{A001,B001,C001,D001}.mp4` (iPhones), HEVC Rext 4:4:4 CRF 16 | 30 Hz, frame `i` | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_NN/cam_00/pinhole/video`, AV1 4:2:0 (NVDEC decodes the 4:4:4 source, `scale_cuda` converts it) |
| ✅ | `gt/IOI_<NN>.npz` (eval), `meta/{IOI_<NN>,A001,B001,C001,D001}.npz` (markerless): `cam_int`, `cam_ext`, `cam_img_w/h` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | Pinhole (K scaled to the stored size) and `world_T_cam` on `/world/rig_NN/cam_00`; translations over 200 units would be read as millimetres (none are) |
| ❌ | Same, `cam_portrait` | static | — | — | Not read: portrait cameras ship upright; `cam_img_w` < `cam_img_h` says it |
| ✅ | Same, `vicon_radial_2` (IOI only) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/rig_NN/cam_00` `vicon_radial_2` (`[cx, cy, k1, k2, k3]`); projections uses it |
| ✅ | Same, eval `is_body_in_img` (frames × people); Dance `visibility` (frames × people × 10,475, float64 0/1) | per frame | visibility | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `DynamicArchetype` (`dataforge.VertexVisibility`) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2D` | `/world/rig_NN/cam_00/pinhole/visibility/person_NN`: `in_image` (all 52 eval sequences), `visible` (list<bool>, the 18 Dance ones); MammaNet's 512 landmarks drawn on Dance |
| ❌ | Same, iPhone `img_abs_path`, `img_rel_path`, empty `bbox` | — | — | — | The upstream JPEG names; the boxes are empty |
| ✅ | `gt/global.npz` (eval): `pose_world`, `pose_trans_world`, `shape`, `gender`, `v_template`, `flat_hand_mean`, `subject_name`, `method_used` | 30 Hz | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/people/person_NN/body/smplx` (`pose`, `trans` per frame, float64 as shipped; `betas`, `v_template` static); `subject`, `gender`, `source`, `fit_method`, `model` on `person_NN` |
| ❌ | Same, `people_len` | — | — | — | Not read: the length of `subject_name` |
| ✅ | Same, `keywords` (eval: the sequence's words, e.g. `WestCoastSwing`, `Whip`, `Side`) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:keywords` |
| ⚠️ | `meta/global.npz` (markerless): `fps`, `frames_len`, `seq_name`, `method_used` (iPhones: `frame_start/end`, `ioi_dir`, `c3d_path`) | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | The clock and `property:capture:{fps,source_num_frames}`, `property:episode:{sequence,fit_method}`; the upstream paths and frame range are not logged |
| ✅ | `pred/params_<XX>.npz`: `poses`, `trans`, `betas` (16), `gender`, `flat_hand_mean`, `mocap_frame_rate` | 30 Hz | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/pred/mamma/people/person_NN/body/smplx` (model output), one person per file in name order; `mocap_frame_rate` must equal `fps` |
| ✅ | Body parameters + the SMPL-X model | 30 Hz | body_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) | `.../person_NN/coco133_xyz` from the posed SMPL-X, all 133 slots, confidence 1.0 |
| ✅ | Body parameters + the SMPL-X model | 10 Hz (every third frame) | body_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `.../person_NN/body/mesh`; empty where the person is absent |
| ✅ | `coco133_xyz` through each camera's `vicon_radial_2` (IOI) or pinhole (iPhones) | 30 Hz | projections | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) | `<pinhole>/coco133_uv_projected/person_NN` (markerless: `<pinhole>/pred/mamma/coco133_uv_projected/person_NN`), stored pixels; no measured 2D ships |
| ✅ | `masks/IOI_<NN>_masks.tar: mask_<frame>_<person>.png` (eval), 0/255 at the native size | 30 Hz | masks | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedImage` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_NN/cam_00/pinhole/masks/person_NN`, a two-colour palette PNG at a quarter of the stored size, laid over the video by a static scale |
| ✅ | `markers/labels_m37.npy`, `markers/vicon_m37.npy`, `markers/baseline_m37.npy` (eval Extra) | 30 Hz | markers | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` | `/world/gt/markers/vicon` and `/world/gt/markers/mosh_baseline`, 37 labelled points, world metres |
| ❌ | `mamma_markerless_dance/bachata_improv_2p_32cam`: `videos_crf24/IOI_<NN>.mp4`, `proxies_720p/IOI_<NN>.mp4`, `meta/IOI_<NN>.npz` | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | A variant tree with no CRF 16 clips and no predictions |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** the SMPL-X parameters (`gt/global.npz`, `pred/params_<XX>.npz`) and the `vicon_radial_2` lens are untyped
`AnyValues`. The parameters need a typed body-model archetype with named fields; the lens needs a lens-model component (Rerun's
`Pinhole` cannot hold it). Visibility uses a named `DynamicArchetype` (`dataforge.VertexVisibility`), not a Rerun built-in.
Every other row uses a matching typed archetype.

## Clocks

The release has no capture timestamps. `video_time` is `frame × 10⁹ / fps` ns from the sequence's own `global.npz` `fps` (30 in
every MPI collection; MammaSyn renders at 6), rounded to the nearest nanosecond, origin at frame 0; `frame_index` is the
frame. Every camera's video, every
label array and every mask tar holds exactly `frames_len` frames; base refuses a video with another count.

## Layers and entities

- **base**: the cameras and videos, capture and episode properties. The pinhole is K at the stored size; the Vicon lens is not
  part of a Rerun pinhole, so 3D content drawn in a camera's image (frustum images) is off by the lens' few pixels near the edges.
- **Ground truth or prediction.** eval's bodies are MoSh++ fits to Vicon markers: ground truth, under `/world/gt/people`. The
  markerless families ship only the MAMMA model's own predictions, so their people live under `/world/pred/mamma/people` and
  their projections under `<pinhole>/pred/mamma/coco133_uv_projected`: the same layout, one prefix swapped (schema §3).
- **body_pose**, per person `NN` (subject order, which is not the sequence name's): `/world/gt/people/person_NN` (markerless:
  `/world/pred/mamma/people/person_NN`) with `subject`, `gender`, `source` (`mosh_gt` or `mamma_pred`, the same tag as
  `property:episode:body_source`), `fit_method`, `model`; the
  shipped parameters at `.../body/smplx`; `.../coco133_xyz` from the posed SMPL-X (144 joints with the face contour, all 133
  slots mapped by name; no shipped confidence, so 1.0).
- **body_mesh**: each person's posed SMPL-X mesh every third frame (10 Hz display layer).
- **projections**: each person's `coco133_xyz` through each camera's lens, in stored pixels, at
  `<pinhole>/coco133_uv_projected/person_NN` (markerless: `<pinhole>/pred/mamma/coco133_uv_projected/person_NN`). The IOI lens is the release's `vicon_radial_2`: `[cx, cy, k1, k2, k3]` in native
  pixels, mapping a distorted pixel to its undistorted one, `u = c + d (1 + k1 r² + k2 r⁴ + k3 r⁶)` with `d` the distorted offset
  from `c`. Projection is the pinhole, then that map inverted by fixed-point iteration (non-converging points are NaN). Checked
  against the eval Dance masks: on the 12 most distorted unoccluded person views the GT silhouettes reach IoU 0.920 with the
  lens and 0.894 without (`test_the_vicon_lens_fits_the_eval_masks_better_than_a_pinhole`). The upstream `capture/undistort.py`
  applies the polynomial in the other direction. The iPhones ship no lens: pinhole. No measured 2D.
- **masks** (eval): one palette PNG per person, camera and frame: index 1 is the person (a colour per person), index 0 the
  transparent background, so the ids stay exact. Stored at a quarter of the video's width and height (Pablo's call, 2026-10-11:
  an overlay needs no more) and laid over it by a static `Transform3D` scale; area downscale with a majority threshold. The
  image is drawn at `opacity` 0.5, set explicitly (at the default 1.0 Rerun 0.38 can draw a translucent PNG's transparent pixels
  black), and each person has its own draw order. Mask `_NN+1` is `person_NN`: the release numbers its masks in subject order
  (checked by silhouette overlap on Dance). An eval sequence missing a mask tar fails its masks layer rather than skipping it.
- **markers** (eval Extra): the 37 Vicon markers MoSh++ held out, and the MoSh++ baseline's prediction of them. They sit at a
  median 15.1 mm from the GT mesh (`test_the_held_out_vicon_markers_sit_on_the_extra_mesh`).
- **visibility** (eval, exoego spec §15): per camera and person, `in_image` on every frame; on Dance also the per-vertex
  `visible` and MammaNet's 512 landmarks (the release's `verts_512.pkl`), posed at every frame (not only at the mesh's third)
  and drawn through the Vicon lens, yellow where seen and near black where hidden.
- A layer a sequence has no source for (masks and visibility outside eval, markers outside Extra) is not written; register skips
  absent layers.
- Default blueprint: the scene (z up, orbital eye; projections and masks stay in the panes) above camera panes in tabs of
  eight: all cameras of a rig of up to 16, eight evenly spaced ones of a 32-camera rig (every 4th). The panes carry the release's
  camera names (`IOI_01`, `A001`) and start with the visibility landmarks hidden, as their dots cover the people on a small
  pane (toggle them in the blueprint panel). Each base rrd embeds its own sequence's layout; the catalog default is the
  family's, and eval's gives all 32 cameras a pane: every take fills tabs 1 and 2, Dance also 3 and 4. Every release sequence
  numbers its cameras without a gap, so rig N is always `IOI_N` (all 251 sequences, 2026-10-26). On rigs of more than four
  cameras the videos are in the 3D view but hidden: toggle them in the blueprint panel. A hidden 3D video is not decoded (Rerun
  0.38.1, Dance sample: viewer CPU 0.5 s over 30 time steps hidden, 128.5 s visible). Table card: the scene without video beside
  the first camera.

## Differences from simplecv

simplecv's `exoego/mamma.py` reads the same release for training views. dataforge differs where the release says otherwise:

- Every person gets COCO-133 keypoints (simplecv: person 0 only).
- Each person keeps its own gender, hand mean and template (simplecv uses person 0's settings for everyone).
- Beta-only GT (`mosh_betas`, eval Extra) has no `v_template`; simplecv indexes it unconditionally and fails.
- Projections apply the Vicon lens (simplecv: pinhole).

## Parity with simplecv

Not run: simplecv's adapter forwards SMPL-X through the same `smplx` package; parity is held against the release instead (the
template-variant, marker and mask tests above).

## Timing

Full run (2026-10-11, RTX 5090, prod env, `d46e20e3`, the release read in place from the NAS, rrds written to
local disk and shipped afterwards): all 251 sequences, 0 failed, 108 min of capture in 154 min of conversion; 220 GB of release
files became 77 GB of rrds (2.9×). Each sequence's total is its in-process time in `timing/convert.jsonl`.

| Family | Sequences | Capture | Convert | × real time | Release read | rrds | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eval | 52 | 23 min | 75 min | 3.21 | 79.6 GB | 9.2 GB | 8.7× |
| markerless-dance | 123 | 67 min | 64 min | 0.96 | 107.8 GB | 54.3 GB | 2.0× |
| markerless-multiple-people | 34 | 8 min | 12 min | 1.43 | 15.5 GB | 11.2 GB | 1.4× |
| markerless-iphones | 42 | 10 min | 3 min | 0.33 | 17.5 GB | 2.2 GB | 8.1× |

- Stages: the transcode (NVDEC 4:4:4 → NVENC AV1) dominates every markerless family (Dance 53.8 of 64 min); eval spends 53.0 of
  75 min on masks (the shipped PNG decode, 16 threads), 19.9 on the transcode. SMPL-X and projections take under 10% everywhere.
- Output by layer (GB): eval base 5.3, body_mesh 2.1, projections 1.1, masks 0.5, body_pose 0.2, markers < 0.1; Dance base 35.7,
  body_mesh 10.0, projections 8.0, body_pose 0.6; multiple people base 5.8, body_mesh 2.9, projections 2.3, body_pose 0.2;
  iPhones body_mesh 1.1, base 0.9, projections 0.1, body_pose 0.1. The meshes and projections (one 133-point row per person,
  camera and frame) are a third to a half of each family's output.
- Labels (2026-10-12): eval's base again for `keywords` and the new `visibility` layer, all 52 sequences in 4.4 h while the
  MammaSyn label pass shared the NAS (transcode 1.5 h, visibility 1.9 h, most of it reading the Dance per-vertex NPZs).
  `visibility` is 2.2 GB, nearly all of it the 18 Dance sequences' per-vertex lists and landmarks.

## Known gaps

- The 3D view draws each camera's video through its pinhole without the Vicon lens.
- simplecv parity was not run.
