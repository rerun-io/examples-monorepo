# AssemblyHands-X

![AssemblyHands-X: the SMPL-X body and skeleton among the cameras, and the projected skeleton in the exo views](media/datasets/assemblyhands-x.webp)

*9012-c07c at 144.9 s in the viewer: the SMPL-X mesh and skeleton among the cameras (top left), the parent's ego views with its
own hands (right), the projected skeleton in the eight exo views (bottom).*

SMPL-X body and hand labels for 20 sequences of [Assembly101](assembly101.md). It is a **sub-dataset**: a catalog dataset
of its own that shows the parent's files with our label layers beside them.

## Source

- Labels: Hugging Face dataset `ut-vision/AssemblyHands-X` @ `26b67e6621849847392214e48088de98c4d480ba` (public), one
  `annotations/smplx/<sequence>.npz` for each of the 20 sequences, 0.14 GB, 234,265 label rows. Code: `ut-vision/AssemblyHands-X`
  on GitHub. Paper: arXiv 2509.23888.
- Body model: SMPL-X v1.1 neutral, `SMPLX_NEUTRAL.npz` of the public mirror `camenduru/SMPLer-X` @
  `9e5548b70b48efe6992faa3b2a418df108542bf7` (sha256 `376021446ddc…`), the file MAMMA also uses.
- How the authors made the labels: whole-body 2D detections (DWPose) in every exo view, triangulated for the upper body;
  AssemblyHands' 3D hands; head points placed by hand and carried by the headset pose; then an SMPL-X fit per frame and per
  sequence, with person masks and a smoothness term. They are a fit, not a measurement. The authors report a 33.6 mm body joint error
  on 100 frames.
- Catalog name `dataforge.<tier>.assemblyhands-x`. The recording ids stay the parent's: `assembly101__<sequence>`, so a segment
  joins to the same segment of `dataforge.<tier>.assembly101`.

**Parent relation.** `parent_layers` (`base`, `hand_pose`, `actions`) are registered by URI from the parent's output root of the
same tier, the folder `assembly101` beside this dataset's own (`--parent-root` overrides it). Nothing is copied, and the
parent's files, layers and catalog dataset do not change. A segment is registered only if it has label layers; a layer
the parent lacks for it is absent. The catalog does not follow the parent: after a rebuild of a parent layer, register
this dataset again with `--replace`.

Videos, cameras, ego poses, `property:capture:*` and `property:episode:*` are therefore the parent's:
[assembly101.md](assembly101.md). Our layers write only `property:body_pose:*` (`source_repo`, `source_revision`, `num_rows`,
`first_frame`, `last_frame`, `rate_hz`, `clock`), `property:body_mesh:*`, `property:projections:*`, `property:soma:*` and
their run records.

## Get the raw data

```bash
export DATAFORGE_RAW_ROOT=/path/to/raw      # labels in $DATAFORGE_RAW_ROOT/assemblyhands-x, the model in .../mamma-body-models
pixi run -e dataforge dataforge-download --list-remote assemblyhands-x         # JSON lines: key, size_bytes, files
pixi run -e dataforge dataforge-download assemblyhands-x --sequences <seq> ... # a subset, plus the body model
pixi run -e dataforge dataforge-download assemblyhands-x                       # all 20 (0.14 GB) and the model (0.11 GB)
```

Every file is checked against the hash the Hub lists at the pinned commit; a rerun skips files that match. The README, the
teaser and `.gitattributes` are not fetched. Convert keeps the labels: they are small, the SOMA-X step reads them again, and every
tier shares them. No account or key is needed.

The videos come from the parent. Convert Assembly101 for the wanted sequences first; discovery then takes the labelled
sequences whose parent `base` exists and prints one line for the others ("14 labelled sequences have no assembly101 base in
…"). Naming such a sequence in `--sequences` is an error.

### Run it

The small tier (six sequences: 9012-c07c, 9015-b05b, 9021-c10a, 9053-c08b, 9071-c14a, 9081-c11b):

```bash
export DATAFORGE_OUTPUT_ROOT=/mnt/nas/ssd-8tb/datasets/dataforge-small/assemblyhands-x   # beside dataforge-small/assembly101
pixi run -e dataforge dataforge-download assemblyhands-x
pixi run -e dataforge dataforge-convert --tier small assemblyhands-x          # body_pose, body_mesh, projections (CPU)
pixi run -e dataforge-soma-x dataforge-assemblyhands-x-soma                    # soma (GPU)
pixi run -e dataforge dataforge-register --tier small assemblyhands-x         # layers, blueprints, table card
```

`dataforge-tier --tier small assemblyhands-x` runs these steps in one go. The smoke tier has the two labelled sequences of the
parent's smoke tree (9021-c10a, 9062-a21).

**All 20 (full tier), the next step.** The same commands without `--tier`, with the output root in the folder that holds the
parent's full tree, or `--parent-root` pointing at it. The parent's full tree has all 20, but its layers are from September 2026, an
older converter version: check its camera nodes first (`exo_cameras` refuses a base whose calibration it cannot read), or
convert the 20 parent sequences again.

## Raw inventory

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `annotations/smplx/<sequence>.npz`: `frame_ids` | 30 Hz, step 2 on a 60 fps index | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (index) | The `frame_index` and `video_time` of every row; first and last also in `property:body_pose:*` |
| ✅ | `annotations/smplx/<sequence>.npz`: `betas` | static | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `betas` of `/world/gt/people/person_00/body/smplx` |
| ✅ | `annotations/smplx/<sequence>.npz`: `transl`, `global_orient`, `body_pose` | 30 Hz | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Same names on `.../body/smplx`, float32 as shipped, bit for bit |
| ✅ | `annotations/smplx/<sequence>.npz`: `left_hand_pose`, `right_hand_pose` | 30 Hz | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | Same names on `.../body/smplx`, float32 as shipped, bit for bit |
| ❌ | `assets/teaser.webp` | static | — | — | A picture for the dataset page |
| ❌ | `README.md`, `.gitattributes` | static | — | — | Documentation and repository settings |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

The keypoints, the mesh, the projections and the SOMA-X body are derived from these files; the release ships none of them.

**Archetype check:** the SMPL-X parameters (`betas`, `transl`, `global_orient`, `body_pose` and both hand poses) are untyped `AnyValues`
for structured data. They need a typed body-model archetype, as in MAMMA, Harmony4D and Ego-Exo4D.

## Clocks

`frame_index` is the release's frame id as an integer, and `video_time = frame_index / 60`, rounded to the nearest nanosecond: the
parent's clock. The ids step by 2 (30 Hz labels on a 60 fps index) without a gap. **The row number is never a time:** the first id is
180 to 1515, and in 6 of the 20 files it is odd.

The ids belong to the **exo** videos. Two faults of the source recordings remain, and the layers do not correct them:

1. **Exo and ego run on two clocks.** The parent's ego videos, ego poses and `hand_pose` rows agree with each other, but the exo
   videos lack frames against them. A label at frame `f` belongs to ego frame `f + lag`. The lag changes within a sequence: at most 3
   frames in 9012, 9015 and 9021, 1 in 9053, 11 in 9071, 0 in 9081; 96 frames (1.6 s) in 9026, outside the small tier. So nothing of ours is
   projected into an ego view, and the parent's hands can trail or lead the label's in fast motion.
2. **An exo camera can lose frames by itself.** Its video then shows a label some frames early. Measured from hand motion in the six small
   sequences: none in 9053; up to 4 frames in 9015 (C10395), 9021 (C10095) and 9081 (C10118); 8 in 9071 (C10095); in 9012 it is 12 in
   C10395, 7 in C10379 and 4 in C10119. At 60 fps, 12 frames are 0.2 s: the skeleton leads the picture there.

In 9051 and 9085 the last label ids lie a few frames past the end of some exo videos.

## Layers and entities

One person, `person_00`; world metres in Assembly101's world, no axis change.

| layer | content | rate |
| --- | --- | --- |
| `base`, `hand_pose`, `actions` | the parent's own files | [assembly101.md](assembly101.md#layers-and-entities) |
| `body_pose` | the shipped SMPL-X parameters and the posed model's COCO-133 keypoints | 30 Hz |
| `body_mesh` | the posed SMPL-X mesh, 10,475 vertices | 10 Hz (every third row) |
| `projections` | the keypoints in the 8 exo cameras | 30 Hz |
| `soma` | our SOMA-X conversion of the body: a derived estimate, not a label | 30 Hz |

**Body pose.** `/world/gt/people/person_00` holds static facts: `source`, `fit_method`, `gender`, `model`,
`seldom_observed_joints`, `lower_body` and `confidence`. `.../body/smplx` holds `betas` (10), `flat_hand_mean = False` (the hand poses are
relative to SMPL-X's mean hand), `pose_layout` and `unfitted`, and per row `global_orient` (3), `body_pose` (63), `left_hand_pose` and
`right_hand_pose` (45 each) and `transl` (3). The jaw, the eyes and the expression are zero in the release; they are stated in
`unfitted`, not logged as rows.

`.../coco133_xyz` (`Points3DWithConfidence`, custom) holds all 133 slots of the posed model. The release ships no confidence, so each
slot has 1.0, which says only that the model places the point. The 68 face points come from a neutral face.

**The legs are regularised.** The table hides them, and the authors advise to mask them out. `seldom_observed_joints` names the
eight leg joints; the COCO-133 slots 11 to 22 (hips to toes) follow from them.

**Mesh.** `.../body/mesh`: `Mesh3D`, about 134 KB a row, hence 10 Hz.

**Projections.** *Measured 2D:* none ships with the labels; the parent's `<pinhole>/coco133_uv` holds Assembly101's own 2D hands.
*Projected 2D:* `<pinhole>/coco133_uv_projected/person_00` holds `coco133_xyz` through the camera's Brown-Conrady lens, in stored
pixels (1280×720). Pose and lens are read from the parent's `base`. A point outside the image has NaN and confidence 0. So has a point more
than 5% past the image corners' rays: there the lens polynomial folds back, and the raw equations put 23 keypoints of 9012-c07c on the wrong place
inside C10379's image.

**SOMA-X.** `/world/pred/soma_x/people/person_00/body/soma/{mesh,joints,params}`: the SMPL-X body refitted with the SOMA-X rig, mesh
at level `xlo`. It is under `pred` because the conversion changes the numbers; the fit errors are in `params` and in
`property:soma:*`. The SMPL-X layer stays beside it as the reference. Each row is fitted on its own at level `low`, without pose correctives.
Range of the six sequence means, then the worst value of any row (mm, 74,257 rows, 2026-12-31):

| error | body (torso, arms) | hands | head | legs |
| --- | --- | --- | --- | --- |
| vertex, same surface point (`low` mesh) | 10.7 to 12.4, worst 66 | 2.4 to 2.8, worst 24 | 2.2 to 3.0, worst 19 | 2.7 to 8.6, worst 68 |
| SMPL-X vertex to the logged `xlo` surface | 9.2 to 10.6, worst 46 | 2.3 to 2.4, worst 18 | 3.6 to 3.8, worst 20 | 7.2 to 10.3, worst 50 |
| joint, constant offset per bone removed | 3.8 to 5.4, worst 47 | 1.2 to 1.6, worst 21 | 1.3 to 2.7, worst 16 | 1.2 to 3.6, worst 28 |

The two rigs place a joint differently in the same body, so the raw joint distance (`*_joint_raw_mm_mean`) is larger and is no fit error.

**Blueprints.** The default layout has the parent's arrangement: the scene with the SMPL-X mesh and skeleton, the four ego views, the eight
exo views with the projected skeleton, and the current fine action. The parent's 3D hands are orange dots. Its 2D hands show in the ego
views and start hidden in the exo views (the blueprint panel shows them). The layout `SOMA-X` puts the SOMA-X body in place of the
SMPL-X mesh. The table card shows the skeleton beside C10118, the camera that faces the person.

## Differences from simplecv

simplecv has no loader for AssemblyHands-X, so there is nothing to compare.

## Parity with simplecv

None: see above. The checks of `tests/test_assemblyhands_x_real.py` take its place (9081-c11b, 2026-12-31):

- The shipped parameters come back from the layer bit for bit, at their frame ids.
- The label's hands against Assembly101's `landmarks3D`, an independent estimate: median distance 18.1 mm at the same frame index, and
  more at every other shift (21.0 mm at -2, 19.0 mm at +2, 35.4 mm at -12). With twice the row number as the frame index it is 173 mm.
- Assembly101 ships its hands in 3D and in pixels: our cameras join the two in all 8 exo views (median below 0.01 px, 99% below 0.1 px).
- The logged pixels equal OpenCV's `projectPoints` on the logged 3D points within 0.001 px.

## Timing

Read `<output_root>/timing/convert.jsonl` with `dataforge.timing.load_records(path, ConvertRecord)`. 9012-c07c (8,174 rows, 272 s
of capture) on 2026-12-31, dataforge-dev, without a GPU: 8.1 s in total, 1.8 s per capture-minute; 6.0 s of it is the SMPL-X forward,
0.9 s the mesh and 1.1 s the projections. Output: `body_pose` 19 MB, `body_mesh` 364 MB, `projections` 55 MB. The six small sequences
make 4.7 GB: `body_pose` 0.17, `body_mesh` 3.3, `projections` 0.53, `soma` 0.70. The `soma` step took 170 s of GPU for the six (RTX 5090, 400 to 560
rows/s with pose and errors, 3.4 GB of GPU memory); its records are in `timing/soma_x.jsonl`.

## Known gaps

- The two clock faults above: labels sit on the exo index, uncorrected per camera, and the ego views carry no label.
- **The recordings of 2021-02-08 lie in a turned world** (9053-c08b and 9054-c01a here; [assembly101.md](assembly101.md#layers-and-entities)). The
  labels share that frame, so the projections are right. Its base needs the `/world` transform of the current converter to stand upright. In the
  small tier the parent's file lacks it, and the catalog holds a corrected copy of 9053-c08b's base from this dataset's own `base/`,
  swapped in with `dataforge-swap-layer`. A register from nothing takes the parent's file again: repeat the swap until the parent is converted again.
- The legs are seldom observed, and the face is not annotated.
- Where Assembly101's own hands and the label's differ by tens of centimetres, Assembly101's are usually the wrong ones (seen in 9015, 9021
  and 9053): do not use `hand_pose` as the truth there.
- Only sequences with labels are here. The other Assembly101 sequences have no body, and the label release has no objects or contacts.
- The six small sequences come first; the 14 others need their parent's base in the tier.
