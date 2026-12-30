# Exo/Ego Rerun Logging Schema (`exoego:v2`, COLMAP-style rigs)

This document is the canonical entity layout for combined exocentric/egocentric
(exo/ego) Rerun recordings. **v2** replaces the flat `/world/{exo,ego}/{name}`
layout with a COLMAP-style **rig** layout: every camera belongs to a **rig** (a
set of sensors with fixed relative poses), and when a rig moves, all of its
cameras move rigidly with it. This is the same model used by
[`live-rerun`](../../live-rerun/docs/rig_schema.md) and
[`slam-evals`](../../slam-evals/docs/schema.md), and it mirrors COLMAP's rig/sensor
concept (<https://colmap.github.io/concepts.html#rigs>).

The shared rig schema types live in `simplecv/rig.py` (re-exported by
`live_rerun.rig`); the logger is `simplecv/rerun_rig_logger.py`; the dataset-agnostic
builder is `BaseExoEgoSequence.build_rig_layout`.

All arrays follow jaxtyping notation and use metres for positions, radians for
axis-angle vectors, and seconds/nanoseconds for timestamps.

## 1. One rig per physical device

- **Exo cameras** — each independent exo camera is its **own static,
  world-anchored rig** (`rig_00`, `rig_01`, …). The rig frame
  coincides with world (`world_T_rig` is implicit identity — **no transform on the
  rig node**), so each camera's `rig_T_cam` equals its `world_T_cam`. A multi-sensor
  exo unit adds more cameras under one exo rig — no schema change.
- **Ego device** — the worn device (Aria, HoloLens, Quest3, HOT3D, UmeTrack, …)
  is **one moving rig** whose `world_T_rig(t)` is the reference camera's
  trajectory. Its cameras are fixed `rig_T_cam` offsets from the reference
  camera (the rig origin, identity `rig_T_cam`). When the loader exposes cameras
  whose relative pose is **not** constant (not rigidly factorable), each ego
  camera falls back to its own single-camera moving rig.
- **Device-anchored world** — world may be a moving device frame such as a
  back-mounted rig; that rig is a static multi-camera exo rig in it. Physical
  motion, if ever recovered, lives on `/world`.
- **Rig indices** — exo rigs take `rig_00..rig_(E-1)` (E = number of exo
  rigs); the ego rig follows at `rig_E`. With no exo cameras the ego rig is
  `rig_00`.

## 2. Transform notation

Right-to-left composition, matching the project-wide rule:

```
cam_points   = cam_T_world @ world_points       # world  → camera
world_T_cam  = world_T_rig @ rig_T_cam           # composes along the entity tree
```

All stored transforms are relative to `/world`; a temporal `Transform3D` a
later layer writes on `/world` is applied by the viewer to every descendant
and is not part of `world_T_cam`.

- The **rig node** `/world/rig_NN` carries `world_T_rig` — for a moving rig this
  is a *temporal* `Transform3D` (logged without `from_parent`, so the stored
  value is `world_T_rig`); a static world-anchored rig carries **no** transform.
- The **camera node** `/world/rig_NN/cam_MM` carries the static `rig_T_cam`,
  logged by `simplecv.rerun_log_utils.log_pinhole` as
  `Transform3D(..., from_parent=True)` (the stored parent→child step is
  `rig_T_cam`; the reference camera's is identity).
- A **tracking dropout** is encoded as a **NaN** `world_T_rig` on the rig node for
  that frame; the whole rig — and every child frustum — disappears for the gap.
  A source-side pose a writer *repaired* to identity is a different thing and must
  not be emitted as one: it keeps its translation and stays visible, and the count
  belongs in that layer's properties (dataforge's msd reports `num_sanitized`),
  because "the source wrote a degenerate rotation here" and "there was no pose
  here" are claims a consumer has to be able to tell apart.

## 3. Entity tree

```
/                               ViewCoordinates (static, at the root — the recording's world convention)
/task                           recording-level text (§12)
/frames                         per-frame source provenance (§14)
/world
  /rig_00                       static exo rig: AnyValues{schema_version, reference?, num_cameras};
                                NO transform (implicit identity)
    /cam_00                     Transform3D = rig_T_cam = world_T_cam (static) + AnyValues{name, kind}
      /pinhole                  Pinhole / PinholeWithDistortion (static; per-frame intrinsics: §6.2)
        /video                  VideoStream (encoded samples, video_time timeline)
        /coco133_uv             Points2DWithConfidence (projected 2D keypoints)
        /depth                  DepthImage (optional)
        /masks/person_NN        a person's mask (§15)
        /visibility/person_NN   what this camera sees of a person (§15)
  /rig_01                       moving ego rig: AnyValues{...} + Transform3D = world_T_rig(t) (temporal)
    /cam_00                     reference camera: Transform3D = identity rig_T_cam (static)
      /pinhole/video, /pinhole/coco133_uv
    /cam_01                     fixed rig_T_cam offset (multi-camera ego devices)
      /pinhole/video, /pinhole/coco133_uv
    /cam_02                     kind "depth": a depth stream on its own pixel grid (§4), e.g. /pinhole/depth only
    /imu_00                     peer sensor (IMU — see §8; emitted by dataforge)
    /mag_00                     peer sensor (magnetometer — see §9; emitted by dataforge)
  /gt                           ground-truth annotations (v1 paths retained, see §5; additions §10–11)
    /env_mesh                   static environment mesh (§5)
    /boxes                      static 3D boxes (§17)
    /people/person_NN           a person's body model and contact (§15)
```

- Entity ids are **zero-padded to two digits** (`rig_00`, `cam_00`) so they sort
  lexicographically in numeric order.
- Positions use metres. Cameras use the OpenCV **RDF** (Right-Down-Forward)
  convention. The root declares the dataset's world convention: `RDF` when
  the world frame is a camera frame. Dataforge's msd/lamaria write
  `RIGHT_HAND_Y_UP`/`RIGHT_HAND_Z_UP` via
  `packages/dataforge/dataforge/world_up.py`; cameras stay RDF.
- See §2 for re-framing the recording with a transform on `/world`.

### Layers versus paths

A recording is usually served as several **layers**: one `.rrd` per sequence per
layer, stacked by the viewer and the catalog on the shared recording id. Paths and
layers answer different questions and never borrow from each other.

- A **path** says what a thing is and where it sits in the scene. It is semantic
  and stable: splitting or merging layers never moves an entity, and a layer's
  name never appears in a path.
- A **layer** says which file a thing came from, what it was built from, and that
  it can be rebuilt alone. Layer names are dataset-local; this document does not
  fix them.
- The only provenance a path carries is `gt` versus `pred`: `gt` is what the
  source shipped, whatever tool the source used to make it; `pred` is what we
  estimated after ingest. Everything else about provenance (source file, model,
  version, parameters) goes in the layer's property group and in static
  `AnyValues` on the entity.
- Each component of an entity is written by exactly one layer. Two layers may
  write one entity: base writes a rig node's static `AnyValues` and the gt layer its
  temporal `world_T_rig`; a `sensor_metadata` layer adds calibration components to
  an `imu_NN` node base declares. Root statics that other layers depend on
  (`ViewCoordinates`, the `AnnotationContext` of §6) are written by the base layer.
- The base layer carries the source's metadata as property groups named for what
  they describe (`capture`, `episode`). Every other layer carries at most two: one
  named after the layer (what it holds; optional when there is nothing to state) and
  `run_<layer>`, the run record the shared writer adds to every layer (command,
  commit, host, wall time). So `property:<layer>:*` and `property:run_<layer>:*`
  always say which file produced a value. A layer that carries only properties is
  not a layer. `dataforge-check-paths` checks these rules on a segment's files.
- A layer that re-renders shipped numbers without changing them stays under `gt`
  (a mesh skinned from shipped joint angles, an asset placed by a shipped pose).
  A layer that changes numbers or adds model output writes under
  `/world/pred/<name>/...` and `/world/rig_NN/cam_MM/pinhole/pred/<name>/...`,
  mirroring the `gt` layout entity for entity so a blueprint or query moves
  between them by swapping one prefix, and two methods can sit side by side.
  Shipped label streams are never edited in place: a smoothing pass over the
  hands is a new layer `hand_pose_smoothed` writing `/world/pred/smoothed/...`,
  not a change to the layer that copies the source.

### Motion paths *(optional, derived)*

```
/world/runs/<source>/trajectory   LineStrips3D, static: the whole path, one point per camera frame, a ui-point radius
/world/runs/<source>/trail        LineStrips3D, one row per camera frame on video_time: the poses since the previous row
```

- `<source>` is `gt`, `slam`, `slam_rs`, `slam_rs_vio`, `colsfm`, or `rig_NN` for a trail derived from that rig's own
  pose by the optional `trail` layer (dataforge: `dataforge-trail`, written for the worn datasets).
- A pause over 1 s in a pose track starts a new strip of the trajectory, and no trail row spans it. The rig keeps its
  last pose through a gap: a NaN pose row hides it (§2) but empties a 0.44 viewer's 3D views, so the path writers do
  not emit one.
- Viewers show a trail through a cursor-relative visible time range (cards 4 s, a chase view 5 s, an overview 10 s);
  nothing else reads these entities.

## 4. Per-rig metadata

`simplecv.rerun_rig_logger.log_rig_static` logs, as static `rr.AnyValues` on each
`/world/rig_NN`:

- `schema_version` = `"exoego:v2"`,
- `reference` = the reference camera's id (e.g. `"cam_00"`),
- `num_cameras`.

`schema_version` and `num_cameras` are required; `reference` is omitted for
a static world-anchored rig whose origin is not a sensor. Readers place its
children by `rig_T_cam` alone. `log_rig_static` still always writes a
reference for single-camera rigs. A writer may add the two optional
rig-level keys `name` (human device label, e.g. `"robocap"`, `"oak"`, an iPhone's
advertised name) and `kind` (device role: `"exo"` / `"ego"` / `"quest"`) — dataforge
emits both, because a capture with several unlike rigs is unreadable without them
and blueprints cannot select entities by their `AnyValues`. Readers must treat them
as optional. Note also that `reference` names a **sensor child**, not necessarily a
camera: a rig whose extrinsics are all expressed in its inertial frame states
`reference = "imu_00"` (dataforge's RoboCap rig does), and a single-camera rig
trivially states `"cam_00"`.

A moving headset rig MAY also carry temporal `AnyValues` on `/world/rig_NN`:
`is_synthesized` (boolean), `pose_source` (the source's string tag), and
`is_pose_valid` (boolean). Copy these per-frame flags only when shipped by the
source; absence means unknown. They describe the rig pose on the same timelines
as that pose and do not replace its `Transform3D` or the dropout rule in §2.

Per camera, on `/world/rig_NN/cam_MM`: `name` (human stream label) and `kind`
(`"rgb"` / `"grayscale"` / `"depth"`, a best-effort content hint).
**Depth cameras.** A depth image on the same pixel grid as a camera's image sits on that camera's `pinhole/depth`. A
depth stream on another grid (another size or lens, such as a low-res ARKit depth map beside the wide camera) gets its
own `cam_MM` with `kind = "depth"`, at that physical camera's `rig_T_cam`, with its own `Pinhole` and
`pinhole/depth` (first writer: dataforge / Gen-HumanEgo `cam_06`). It has no video, so readers that look for video
cameras skip it; `num_cameras` counts the video cameras only. Readers must also treat as
optional the three further per-camera keys `camera_model`,
`distortion_valid_radius` and `image_rotation_cw_deg`, which dataforge writes for
the Monado SLAM Datasets.
`camera_model` is the **dataset's own model tag**, copied through uninterpreted
(e.g. `"kb4"` / `"pinhole-radtan8"`, basalt's names): this schema fixes no
vocabulary for it, and a reader that does not recognise a tag falls back to the
distortion component, which is authoritative. `distortion_valid_radius` is the
radius in normalized image coordinates past which that model stops holding; a
writer whose source states a non-positive radius must **omit the key** rather
than emit it, because the formats that carry one (basalt's `rpmax`, whose
non-positive value disables the check) mean "no limit" by it, and a reader
seeing `0.0` would conclude the model holds nowhere.
**Camera models on `pinhole`.** The `Pinhole` is what a viewer draws and projects with: a plain pinhole. A camera
whose model is more than a pinhole also carries `simplecv.components.DistortionModel` (a name) and
`simplecv.components.DistortionCoefficients` (a float32 list) on the same entity (`PinholeWithDistortion`), and those
are authoritative. For `brown_conrady` and `kannala_brandt` the `Pinhole` focal is the model's own (it is also the
paraxial focal), and the coefficients are only the distortion. A model whose focal is *not* a pinhole focal states
its own intrinsics in the coefficients, and the `Pinhole` holds the paraxial approximation only: the unified sphere
(Mei, `simplecv.camera_parameters.MeiParameters`) is logged as `mei_v6_unified` (`gamma_x, gamma_y, xi,
half_field_rad, d0 .. d12`) or `mei_v3_unified` (`... k1, k2, k3, p1, p2`), with the `Pinhole` focal
`gamma / (1 + xi)`: drawn with `gamma`, a 200 degree lens (xi 2.3) is a 55 degree frustum, 1 + xi times too narrow.
The older names `mei_v6` / `mei_v3` (coefficients without gamma, `gamma` as the `Pinhole` focal) are still read, so
bases written before the unified names keep their meaning; readers go through `MeiParameters.from_catalog` (or
`CatalogCameraCalibration.mei`), which takes both.

`image_rotation_cw_deg` is a **clockwise rotation of 90, 180 or 270 degrees that
the writer already applied to this camera's encoded frames**, for a sensor
mounted rolled: the intrinsics, the distortion and the `rig_T_cam` on the same
node describe the rotated image, so a reader that only projects needs nothing
from this key — it is there for one that relates the video back to the raw sensor
readout. A writer that applied no rotation must **omit the key** rather than emit
`0`, which would state a decision where none was made. The reference camera of a
**multi-camera** rig gets a green frustum tint; single-camera rigs are untinted.

## 5. Ground-truth annotations (paths unchanged from v1)

GT lives under `/world/gt/...`, independent of the rig layout:

```
/world/gt/coco133_xyz                  Points3D + KeypointConfidence3D  (Float "n_frames 133 3/…")
/world/gt/mano/{left,right}/mesh       Mesh3D (verts metres, shared faces)
/world/gt/mano/{left,right}/...        global_orient / hand_pose / betas / mp_21
/world/gt/env_mesh                     Mesh3D (static environment)
/world/gt/boxes                        Boxes3D (static 3D boxes, §17)
```

Skeleton class IDs share the root `AnnotationContext` (§6):

| Class ID | Layout | Writers |
|---|---|---|
| 0 | COCO-wholebody 133 | Existing exoego writers |
| 100 | `left_hand` box (§13) | simplecv `Coco133RoiLayer`; reserved for dataforge |
| 101 | `right_hand` box (§13) | simplecv `Coco133RoiLayer`; reserved for dataforge |
| 102 | `full_body` box (§13) | simplecv `Coco133RoiLayer`; reserved for dataforge |
| 103 | `face` box (§13) | dataforge / SHOW3D base |

### Projected 2D keypoints (per camera, derived)

```
/world/rig_NN/cam_MM/pinhole/coco133_uv   Points2DWithConfidence  (Float "n_frames 133 2")
```

Each camera stores its own 2D projections beneath its `pinhole` entity. Missing
points are `NaN` with confidence `0.0`. A parallel prediction layout under
`/world/pred/<name>/...` and `/world/rig_NN/cam_MM/pinhole/pred/<name>/coco133_uv`
is **reserved but not emitted by the current writer**; `<name>` identifies the
method so several predictors can coexist beside `gt` (§3, Layers versus paths).

### Surveyed control points *(emitted — first writer: dataforge / LaMAria)*

A **surveyed control point** is a point of the world whose coordinates a survey
measured, independently of any capture: LaMAria's `R_11`-onwards sequences ship 5
to 15 of them, tags photographed along the walk and levelled in Switzerland's
LV95/LN02 grid. It is ground truth about the *world*, not about a body in it, so
it sits under `/world/gt/` beside the §5 annotations above, and its per-camera
detections sit under that camera's `pinhole` exactly as `coco133_uv` does:

```
/world/gt/control_points               Points3D + labels (static; positions metres, world frame)
/world/rig_NN/cam_MM/pinhole/cp_uv     Points2D + labels ("n_detections 2", video_time)
```

- The 3D points are **static**: a survey is a property of the world, not of a
  moment. The 2D detections are temporal, one row at the timestamp of the frame
  the tag was detected in, so a detection lands on its own frame.
- Positions are in the recording's own world frame, i.e. after whatever origin
  translation that frame carries (LaMAria subtracts a fixed LV95/LN02 origin so
  metres stay small). A reader treats them as metres like any other position.
- A point the survey **never levelled** has no height. Its `z` is a placeholder,
  so it is drawn in a distinct colour and its label says so (`OB1881 (no
  height)`), and its unknown height uncertainty never reaches Rerun — a `NaN`
  radius is not a radius.
- Radii are a **marker size**, not a measurement: survey uncertainties are
  centimetres, which is invisible against a kilometre of walking, so the writer
  floors the radius and only lets a genuinely uncertain point grow past it.
- A camera whose detector found nothing (LaMAria runs its tag detector on the
  SLAM pair only, never on the RGB camera) gets **no** `cp_uv` entity rather than
  an empty one.
- Emitting control points did not change any existing path, so the schema version
  stays `exoego:v2` — the same additive precedent as §8 and §9.

## 6. Validation rules

When ingesting a recording:

1. Read `schema_version` (`"exoego:v2"`) on any `/world/rig_*` node; refuse older
   revisions (the v1 flat layout has no reader).
2. Walk `/world/rig_*/cam_*`. Each calibrated camera has a static `Pinhole`/
   `PinholeWithDistortion` and a static `rig_T_cam` `Transform3D`. A camera whose
   intrinsics change per frame (autofocus breathing: ARKit ships a K per frame)
   logs, on the same entity, only `Pinhole:image_plane_distance` static (its
   static Pinhole) and one row per frame holding `Pinhole:image_from_camera` and
   `Pinhole:resolution` (the 0.44 viewer resolves a pinhole from its temporal
   rows and draws nothing from rows without a resolution). The resolution is
   never static: a static resolution makes the entity a pinhole on every
   timeline, also those without K rows, and the viewer warns "missing transform"
   there.
   The rows sit on `video_time` and, in a frame-indexed recording, on
   `frame_index` (the nearest frame, as for the videos), so K resolves on either
   timeline; per-frame distortion rows do the same. Readers take the intrinsics
   latest-at the frame time. A static component shadows a temporal one of the
   same name, so the per-frame `image_from_camera` is never also logged static.
3. A **moving** rig has a temporal `world_T_rig` on its rig node; a **static** rig
   has none (implicit identity). Treat a temporal transform on an exo rig as an
   error.
4. GT tensors resolve under `/world/gt/...` when `config.load_labels` is true.
5. Use `video_time` everywhere; a frame-indexed source additionally stamps
   `frame_index` (sequence) on frame-aligned rows (§14). Dataforge exposes it
   as `schema.FRAME_INDEX`. Native-rate sensors keep their own sample times (§8).
   SelfCap also stamps `capture_time`, the as-cut duration clock; curation shifts only `video_time`.
6. Every non-camera peer sensor (`/world/rig_*/imu_*`, `/world/rig_*/mag_*`) has a
   static `Transform3D` (`rig_T_imu` / `rig_T_mag`) and a static `kind`
   (`"imu"` / `"mag"`). This is a **writer-side** rule for now — dataforge's
   `logging_toolkit._log_sensor_node` is the only thing that enforces it, and no
   reader rejects a recording that breaks it — but a sensor node without its
   transform is still wrong, because a reader then cannot place its samples in
   the rig frame. A magnetometer's `field`
   is in the sensor's native units, which are only known when it carries a `unit`
   AnyValue — treat an absent `unit` as uncalibrated counts, never as tesla. The
   optional `heading` child is derived, so a reader may ignore it entirely.

7. A reader that walks the transform tree to compute `world_T_cam` stops at
   `/world`: it must not include that node's optional `root_T_world`
   transform (§2).

8. Log one static `AnnotationContext` at `/`, as all existing exoego writers
   do. Merge the hand skeleton class (§10), the box classes (§13) and all other
   annotation classes into that context, using the class IDs in §5. In a layered
   recording the base layer writes it (§3, Layers versus paths), so boxes in base
   resolve their classes without any other layer present.

The read side of these rules is `simplecv/catalog_rig_layout.py`: `parse_rig_layout`
turns a catalog schema back into typed cameras (video stream, moving rig, rig `kind`,
calibration presence, camera-node markers). Consumers add only their selection policy
on top of it instead of parsing entity paths themselves.

## 7. Dataset author checklist

`BaseExoEgoSequence.build_rig_layout` produces single-camera exo rigs;
dataforge writes multi-camera exo rigs directly.

## 8. IMU *(emitted — first writer: dataforge / RoboCap dev0)*

The rig model treats **every sensor as a peer child of the rig**, so a non-camera
sensor slots in alongside the cameras without nesting under one. The first such
sensor is the **IMU**: ego devices like **Project Aria** (RGB + SLAM cameras *and* IMUs) and
the **RoboCap** capture rigs carry inertial data, and `SensorKind` in
`simplecv/rig.py` already reserves `"imu"` for exactly this.

**Layout** (mirrors `slam-evals`' `-vi` inertial modalities). `dataforge`'s RoboCap
converter (`packages/dataforge/dataforge/datasets/robocap.py`) is the first writer that
actually emits it; simplecv's own exo/ego writer still does not.

```
/world/rig_NN/imu_MM        Transform3D = rig_T_imu (static) + AnyValues{name, kind="imu"}
  /gyro                     Scalars (3-component, rad/s)  — angular velocity, video_time
  /accel                    Scalars (3-component, m/s²)   — linear acceleration, video_time
```

- The IMU is a **peer of the cameras** (`/world/rig_NN/imu_MM`), **not** nested under
  a camera, carrying its own static `rig_T_imu` offset in the rig frame — exactly the
  `slam-evals` convention (its `imu_0` sits beside `cam_0`). `imu_MM` is zero-padded
  via `entity_id("imu", j)` (`INDEX_WIDTH=2`) and peer-indexed independently of the
  cameras.
- A rig may carry **several** IMUs (`imu_00`, `imu_01`, …) — e.g. Aria's two IMUs —
  just as it carries several cameras.
- On a **moving** ego rig the IMU rides the rig's `world_T_rig(t)` like every other
  sensor; its `gyro`/`accel` samples are logged on the shared `video_time` timeline,
  as `slam-evals` does.
- Samples are logged **raw, at their native rate, without interpolation or
  resampling**, as columnar `rr.Scalars` batches (three components per row:
  x/y/z) on `video_time`. Readers must not assume IMU rows line up with video
  frames.
- Adding IMUs is **mechanical** — a new peer entity plus the already-reserved `"imu"`
  kind, no new vocabulary. Emitting IMU data did not change any existing path, so
  the schema version stays `exoego:v2`.
- **RoboCap status / TODO:** dataforge v1 emits the middle IMU (`dev0`) only, as
  `imu_00`; `dev1`/`dev2` and a multi-IMU blueprint layout (one gyro/accel pane pair
  per IMU) are still TODO. Legacy RoboCap ingestion picks raw **camera** time for
  `video_time` and subtracts 14,902,432 ns from IMU timestamps. This inherited
  Basalt approximation matches the median of Cap A's four coverage-camera
  factory offsets; it is not independently validated for every camera or device.

### Optional static calibration

Log `simplecv.imu_calibration.ImuCalibration` on the IMU entity with
`static=True`. Each field is independently optional: omit unknown values;
zero represents a known zero. Existing recordings without these fields remain
valid. VIO consumers may require a complete noise model and should name missing
fields rather than substitute another device's calibration.

| Field | Meaning / units |
|---|---|
| `gyro_noise_density` | Isotropic continuous-time white noise, rad/s/√Hz |
| `accel_noise_density` | Isotropic continuous-time white noise, m/s²/√Hz |
| `gyro_bias_random_walk` | Bias random walk, rad/s²/√Hz |
| `accel_bias_random_walk` | Bias random walk, m/s³/√Hz |
| `rate_hz` | Nominal sensor sample rate; not measured stream cadence |
| `source` | Calibration source and any assumption or placeholder status |

Values are scalars: one value per quantity for all three axes. A source that
states them per axis (basalt) is accepted only when the three are equal; unequal
values are an error, never averaged.

The catalog column is, for example,
`/world/rig_00/imu_00:simplecv.ImuCalibration:gyro_noise_density`.
`ImuCalibration.from_catalog(table, imu_entity)` reads a static query into the
same typed record. The archetype describes fixed sensor parameters, not the
time-varying bias estimated by SLAM. It does not encode spatial extrinsics;
those remain the existing `Transform3D`.

### Calibration timing versus applied correction

The calibrated offset is a property of the source; the applied correction is a
property of the conversion. They are logged apart, both `static=True`.

**Applied correction**: `simplecv.imu_calibration.ImuTimeShift` on the IMU entity.

| Field | Catalog column | Meaning / units |
|---|---|---|
| `applied_ns` | `/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns` (int64) | Signed relative alignment shift already added to the source IMU stamps during ingestion, in ns: `t_logged = t_raw + applied_ns`; applies to the gyro/accel children. |
| `source` | `...:simplecv.ImuTimeShift:source` | Where the shift comes from, or "none applied". |
| `spread_ns` | `...:simplecv.ImuTimeShift:spread_ns` (int64) | Spread of the per-camera offsets the shift was averaged from, in ns (RoboCap); absent when not averaged. |

`ImuTimeShift.from_catalog(table, imu_entity)` reads it. Readers accept only the
typed records in this section. Layers written before these archetypes state the
same values as untyped `AnyValues` columns (`applied_time_shift_ns`,
`time_shift_source`, `time_shift_spread_ns`, `camera_imu_time_offset_ns`,
`time_offset_reference`, `time_offset_source`, and `gravity_ms2` on the IMU). A
segment that carries such a column and not the typed record's key field
(`applied_ns`, `offset_ns`, `magnitude_ms2`) is refused with an error that names
the column: rewrite its `sensor_metadata` layer, or reconvert it. Where a
rewritten layer sits over a base that keeps the old columns, the typed record is
read and the old columns are ignored. Readers also refuse a malformed typed
column: one valid value of the field's Arrow type (float64, int64 nanoseconds
with component type `simplecv.components.Nanoseconds`, or text), never coerced.

**Calibrated offset**: `simplecv.imu_calibration.CameraImuTimeOffset` on each camera entity.

| Field | Catalog column | Meaning / units |
|---|---|---|
| `offset_ns` | `/world/rig_00/cam_02:simplecv.CameraImuTimeOffset:offset_ns` (int64) | Factory estimate: `t_imu = t_camera + offset_ns`, in ns. |
| `reference` | `...:simplecv.CameraImuTimeOffset:reference` | Full path of the IMU entity the offset is to. |
| `source` | `...:simplecv.CameraImuTimeOffset:source` | The calibration entry it comes from. |


The applied correction describes a relative sensor alignment adjustment, not a
shared timeline-origin change such as subtracting capture start from all sensors.
For legacy RoboCap it is **-14,902,432 ns**. Log an explicit `0` where ingestion
applied no relative correction; absence means unknown, and a VIO consumer that
needs the shift refuses the recording. These fields describe existing timestamps
and must not trigger a second relative correction. Kalibr's floating-point
seconds are rounded to integer nanoseconds at ingestion.

### Gravity

`simplecv.imu_calibration.Gravity`, logged once on `/world` with `static=True`:
gravity belongs to the world the recording was made in, not to one sensor, and a
rig with two IMUs must not state it twice.

| Field | Catalog column | Meaning / units |
|---|---|---|
| `magnitude_ms2` | `/world:simplecv.Gravity:magnitude_ms2` | Gravity magnitude, m/s². |
| `source` | `/world:simplecv.Gravity:source` | Where the value comes from. |

Absent means unknown; slam-rs then uses 9.81 m/s². A synthetic dataset states the
value its IMU was generated with (TartanAir: 9.8). `Gravity.from_catalog(table, "/world")`
refuses a table that holds an untyped `gravity_ms2` on any entity (an unmigrated
layer) and no typed magnitude, instead of reading it as unknown; query the IMU
entity together with `/world`.

Calibration and timing provenance belong to the recording. dataforge writes each
record a source states in the segment's static-only `sensor_metadata` layer, never in the
base, so they can be rewritten, or added to an existing catalog segment, without
rewriting its videos, samples, or poses. No existing entity paths change, so this
optional extension remains `exoego:v2`.

## 9. Magnetometer *(emitted — first writer: dataforge / Monado SLAM Datasets)*

The magnetometer is the second peer sensor, and it needed no new vocabulary beyond
the `"mag"` kind: it is an IMU-shaped stream (timestamps plus xyz) that happens to
measure a field rather than motion. Headsets carry one next to the IMU — the
**Monado SLAM Datasets** ship one per sequence for the Reverb G2 and the Odyssey+ —
and it is the only sensor that observes an absolute heading, so a downstream
yaw-drift evaluation wants it beside the video and the inertial data.

**Layout** (the §8 shape, one entity down):

```
/world/rig_NN/mag_MM        Transform3D = rig_T_mag (static) + AnyValues{name, kind="mag", unit?}
  /field                    Scalars (3-component, sensor's native units) — video_time
  /heading                  Arrows3D (unit field direction × a fixed length) — video_time, derived
```

- The magnetometer is a **peer of the cameras and the IMU** (`/world/rig_NN/mag_MM`),
  with its own mandatory static `rig_T_mag`, exactly as §8 requires of `imu_MM`.
  `mag_MM` is zero-padded via `entity_id("mag", j)` and peer-indexed independently.
- `field` is logged **raw, at its native rate, without interpolation, in the sensor's
  own units**. Consumer headsets ship unlabelled counts, and inventing a calibration
  would be worse than saying so; the optional `unit` AnyValue records the units when a
  dataset actually documents them. MSD's Reverb G2 / Odyssey+ files are unlabelled
  50 Hz xyz whose total field sits around 300 — consistent with milligauss, which is
  an inference and not a claim the files make, so dataforge writes no `unit` for them.
- `heading` is a **derived visualization aid**, not data: the same samples normalized
  and scaled to a fixed length (0.15 m by default) so the field direction is legible
  in the 3D view while riding the rig's `world_T_rig(t)`. Rows whose field norm is 0
  (a dropout) get no arrow rather than a NaN direction. A reader that wants the field
  reads `field`; `heading` may be dropped or regenerated at will.
- Emitting a magnetometer did not change any existing path, so the schema version
  stays `exoego:v2`.
- **Status / TODO:** `SensorKind` in `simplecv/rig.py` now lists `"mag"` beside
  `"imu"`, but simplecv's own exo/ego writer still emits neither; dataforge
  (`packages/dataforge/dataforge/logging_toolkit.py`, `log_magnetometer`) is the only
  writer.

Specified here; writers land in dataforge's SHOW3D PRs (base, hand_pose, object_pose, captions layers).

## 10. Hands

UmeTrack hand annotations preserve the source's 21-landmark layout and subject
model. §5 MANO and §10 UmeTrack may coexist; a reader picks by presence,
and neither is derived from the other.

**Layout:**

```
/world/gt/coco133_xyz                      Points3DWithConfidence (133, world frame, metres, class 0; hands fill 91..132 + body wrists 9/10)
/world/gt/hands/profile                    TextDocument (static, media type application/json)
/world/gt/hands/{left,right}
  /joint_angles                           AnyValues{joint_angles} (22 radians)
  /wrist                                  Transform3D = world_T_wrist (temporal)
  /confidence                             Scalars (one value, every frame)
  /mesh                                   Mesh3D (optional derived layer)
/world/rig_NN/cam_MM/pinhole/coco133_uv    Points2DWithConfidence (133, source projections, class 0)
```

- `wrist` follows the sparse-pose convention below; `joint_angles` has rows
  only where the source supplies them. Keypoints are NOT a per-dataset layout:
  hands go through `assembly21_to_coco133` into the shared COCO-133 stack
  (`world/gt/coco133_xyz`, class 0, dense 133 points every frame, per-keypoint
  confidence = that hand's confidence, 0 where the hand is absent), logged with
  `simplecv.rerun_custom_types.Points3DWithConfidence`, exactly as the
  simplecv exoego writers do. Wrist-frame
  landmarks are never logged as their own entity; they are the skinning of
  `joint_angles` with the profile.
- **Source threshold.** When a dataset publishes a recommended confidence
  threshold, the shared COCO-133 stack places a hand only above it; at or below
  it the slots are NaN with confidence 0, exactly like an absent hand, and the
  shipped value survives on `/confidence`. SHOW3D's Hub README sets `> 0.5`
  ("cuts most failures without throwing away usable data") and calls `> 0`
  "low-quality frames you usually want to drop"; at 0.04 its landmarks float
  over empty floor. Derived meshes (§10 `mesh`, §11 `mesh`) use the same cut.
- For hands and objects (§11), pose rows are sparse: emit them only where
  the source ships a pose, whatever its confidence (SHOW3D ships wrists on
  many confidence-0 frames; they stay). `confidence` has one row on **every
  frame**, with `0` when no pose exists. Consumers use confidence to identify
  gaps and to apply the source threshold; they must not carry the last pose
  forward as valid.
- `coco133_uv` holds the dataset's shipped projections in encoded-image pixels
  (`Points2DWithConfidence`, class 0, dense 133 rows, NaN + 0 confidence where
  the source has no point), only for cameras with those annotations. Do not
  substitute newly computed projections for shipped values. Pane rule: a
  rectified pinhole pane shows the viewer's projection of `coco133_xyz` and
  excludes `coco133_uv`; a camera with a distortion model shows `coco133_uv`
  and excludes `coco133_xyz`, because Rerun's Pinhole cannot project through
  distortion. Both stay in the recording.
- `profile` holds the per-subject hand model as a static `TextDocument` whose
  media type is `application/json`; the text is the verbatim source JSON. Logged
  geometry and wrist translations are metres.
- A separate derived layer MAY add `mesh`: static `triangle_indices` and
  temporal `vertex_positions` in metres, world frame, one row per frame:
  skinned vertices where a wrist exists above the source threshold, an empty
  row otherwise, so the viewer's latest-at never holds a stale mesh. The
  sibling `wrist` does not transform this mesh.

## 11. Objects

Tracked rigid objects have one entity per object, independent of the cameras.

**Layout:**

```
/world/gt/objects/<alias>                  Transform3D = world_T_object (temporal)
  /confidence                             Scalars (one value, every frame)
  /mesh                                   Asset3D or Mesh3D (static, optional layer)
                                          + Scalars (the object's confidence, every frame)
```

- `<alias>` is the dataset's own object name. Translations and mesh coordinates
  use metres; a mesh is in the object frame and inherits `world_T_object`.
- Pose and confidence rows follow the sparse-pose and every-frame-confidence
  convention in §10.
- A separate layer MAY add a static `Asset3D` or `Mesh3D` at `mesh`; absence of a
  mesh does not remove the object's pose or confidence.
- A static mesh under a sparse pose is held at its last pose by the viewer's
  latest-at, and a `Clear` on the pose entity drops it to the rig origin. The
  mesh layer therefore also logs a temporal `albedo_factor` on `mesh`: opaque
  where the object is posed above the source threshold, fully transparent
  otherwise, rows only where visibility changes. Geometry readers ignore it;
  the pose stream on the parent is untouched.
- The mesh layer MAY repeat the object's `confidence` as `Scalars` on `mesh`, one
  row every frame, so the value behind the alpha shows when the mesh is selected
  and sits beside it in a query. `/confidence` on the object remains the record.

## 12. Captions/text

Recording-level captions and instructions live outside the spatial tree.

**Layout:**

```
/task/instruction                         TextDocument (static, text/markdown)
```

- Store recording-level text as a static markdown `TextDocument` at
  `/task/instruction`. Also store the instruction/caption as a segment property,
  following `rerun-io/rrd-datasets`, so catalog queries can find it without
  loading the text entity. SHOW3D uses `episode.overall_caption` for its overall
  caption; the document may include the source's structured caption fields.

## 13. 2D boxes

Axis-aligned boxes on a camera image: faces, hands, bodies, objects. They sit
under the camera's `pinhole` like `coco133_uv`, so they land on that image and
on nothing else.

**Layout:**

```
/world/rig_NN/cam_MM/pinhole/boxes/<label>        Boxes2D (temporal): shipped or GT boxes
/world/rig_NN/cam_MM/pinhole/pred/boxes/<label>   Boxes2D (temporal): our predictions
```

- `<label>` names what the box encloses, from simplecv's `Coco133RoiLayer`
  vocabulary: `left_hand`, `right_hand`, `full_body`, `face`. Each box carries the
  matching `class_ids` (100-103, §5) from the root `AnnotationContext`, so colours
  agree with the skeleton. `object` is reserved: the object alias goes in
  `labels`, and its class id is assigned when the first writer needs it.
- One entity per label. Kinds differ in cadence (face boxes exist only on
  annotated frames, hand boxes on every frame), and one entity per label keeps
  blueprint toggles, queries and clears independent.
- Coordinates are encoded-image pixels, after any image rotation or resize. A
  frame the source annotated with no boxes has an empty batch, so boxes from a
  previous frame do not persist.
- Shipped boxes go under `boxes/`, whatever the source drew them for. Why the
  source drew them is provenance and goes in static `AnyValues` on the entity:
  SHOW3D's `boxes/face` carry `source="blur_info"` because they are the regions
  Meta blurred, and logging them applies no blur to video pixels. Boxes we
  detect ourselves go under `pred/boxes/<label>` (§3, Layers versus paths).
- Blueprints hide box entities by default.
- 3D boxes in the world frame: §17.

## 14. Per-frame source provenance

Frame provenance preserves source identity and missing-camera information.

**Layout:**

```
/frames                                   AnyValues (one row per source frame)
  source_frame_id                          integer source frame identifier
  source_timestamp_s                      float64 source timestamp, seconds
  missing_cameras                         list of source camera names (strings)
```

- These are columns on `/frames`, not child entities. Preserve source values;
  `missing_cameras` is an empty list when every camera is present. A missing
  camera keeps its assigned `cam_MM` index; do not renumber later cameras.
- When the source has a frame index, use **two timelines** on frame-aligned
  rows: `video_time` (duration) and `frame_index` (sequence, the source index).
  SHOW3D sets `video_time = source_timestamp_s - first_source_timestamp_s` and
  keeps the original timestamp in the provenance column. The source frame ID
  and index may differ.
- Native-rate sensors retain their own `video_time` samples (§8–9); this rule
  does not resample them onto camera frames.

## 15. People *(emitted — first writer: dataforge / MAMMA)*

Whole-body labels of one or more people: a fitted body model, what it touches,
and what each camera sees of it. Each person has one entity under
`/world/gt/people`; each camera has one child per person under its `pinhole`,
so a per-camera label lands on that image and on nothing else (§13).

**Layout:**

```
/world/gt/people/person_NN                AnyValues (static): subject, gender, source, fit_method, model, + source metadata
  /body/smplx                             AnyValues: static shape (betas, ...); temporal pose (165) + trans (3), NaN where absent
  /body/mesh                              Mesh3D: static topology, temporal vertex_positions (world metres), empty where absent
  /coco133_xyz                            Points3DWithConfidence (133, class 0, world metres)
  /contact/floor                          dataforge.VertexContact{in_contact} + Points3D (the contacting vertices)
  /contact/person_MM                      dataforge.VertexContact{signed_distance, in_contact} + Points3D
/world/rig_NN/cam_MM/pinhole
  /masks/person_NN                        EncodedImage: the person's mask, + static Transform3D scaling it over the video
  /coco133_uv_projected/person_NN         Points2DWithConfidence: coco133_xyz through the camera's full lens model (derived)
  /visibility/person_NN                   dataforge.VertexVisibility{visible, in_image, visibility_rate} + Points2D (landmarks)
/world/gt/markers/<kind>                  Points3D + labels: motion-capture markers (vicon measured, mosh_baseline fitted), world metres
```

- People whose bodies are model output (MAMMA's markerless families ship only the MAMMA model's predictions) use the same
  layout under `/world/pred/<name>/people/person_NN`, and their per-camera children under `pinhole/pred/<name>/...` (§3).
- `person_NN` is the source's person index, zero-padded. A writer does not
  renumber people; a person absent from a frame keeps its index. The same `NN`
  names the person in every per-camera child, and `MM` in `contact/person_MM`
  is the partner's index.
- **Per-vertex labels** are lists in the body model's vertex order, the order
  of `body/mesh`'s `vertex_positions` (SMPL-X: 10,475). Each entity carries
  static `AnyValues{n_vertices, topology}` so a reader can check the length
  before it indexes. The list is the record; the `Points3D`/`Points2D` beside
  it are a drawing of it.
- **Rows.** Per-vertex entities have a row on every frame the recording has.
  Where the person is absent, or the source does not label them in that view,
  the lists and the drawing are empty, so the viewer's latest-at never holds a
  stale label.
- `contact/floor`: `in_contact` (list<bool>) is true where the source marks a
  vertex as touching the floor. `Points3D` places the true vertices on the
  posed body of that frame.
- `contact/person_MM`: `signed_distance` (list<float16>, metres) is each
  vertex's distance to person `MM`'s surface as the source shipped it, negative
  inside (interpenetration). `in_contact` is derived: `signed_distance <
  contact_threshold_m`, so interpenetration counts as contact, computed on the
  distance as shipped before it is stored at lower precision. The threshold is
  a static `AnyValues{contact_threshold_m}` on the entity. A source distance
  that does not name its partner is written only for two-person scenes, where
  the partner is the other person; a writer refuses it in a larger scene.
- `visibility/person_NN`: each component is optional; a source writes the
  ones it ships, and `AnyValues{n_vertices, topology, landmark_vertex_ids}`
  only beside a per-vertex `visible`. `visible` (list<bool>) is true where the camera sees the
  vertex. `in_image` (bool) says whether the body is in the camera's image at
  all. `visibility_rate` (float32) is the source's per-view score, verbatim
  under its own definition. `Points2D` draws a fixed vertex subset (static
  `AnyValues{landmark_vertex_ids}`; MAMMA: MammaNet's 512 landmarks) in
  stored-image pixels, coloured visible or hidden: the lens projection of
  `body/mesh` at those vertices. A source that also ships its own 2D
  projection must agree with it (MAMMA's `vertices2d` do, to 0.0004 px), so
  the record is not duplicated. A source without `visible` draws no landmarks.
- Contact a source did not ship (self-contact, contact computed from our
  meshes) is an estimate: it goes under
  `/world/pred/<name>/people/person_NN/contact/...` (§3, Layers versus paths).
- Contact and visibility do not change the body: a reader that ignores them
  reads the same person.

## 16. Preview layer *(optional — first writer: dataforge / `dataforge-preview`)*

A segment may carry a **preview** layer: a short, small copy of what its segment-table card shows, so a table of many
cards loads fast. A reader that ignores it reads the same segment. The layer holds nothing new: every entity in it is a
copy of an entity the other layers write.

**Layout:**

```
/__properties/preview                    property group: window_start_ns, window_end_ns, source_camera, width, height, encoder
/preview/<path>                          a copy of <path> (e.g. /preview/world/gt/hands/left/...), window rows only
/preview/camera                          static Transform3D, identity, parent_frame = tf#/preview/<source camera entity>
/preview/camera/pinhole                  the source camera's Pinhole, intrinsics and resolution scaled to the preview video
  /video                                 VideoStream: the source camera's video, re-encoded (AV1, fitted inside 480x270, keyframe every 30 frames, no B-frames)
  /<child>                               the source pinhole's other children the card draws, 2D positions scaled the same way
```

- **Layer** `preview`; **timeline** `preview_time` (duration). Its values are the copied rows' values of the dataset's
  video clock: `video_time`, or the clock the video pointers name (§18; `capture_time` for GSI in place). Only rows
  inside the window exist, and the layer has no other timeline. A card set to `preview_time` loops over the window.
- **Window**: the whole segment if it lasts 15 s or less, else its middle 15 s, on that clock of the source camera's
  video; a pointed camera's video is read at the stream its pointer names. Video samples are decoded from the keyframe before the window. The latest row before the window of each copied component is kept at the
  window start, so state set before the window holds in it. `window_start_ns` (inclusive) and
  `window_end_ns` (exclusive) record it.
- **Source camera**: the reference camera (§4) of the ego rig (`kind = "ego"`) if there is one, else of `rig_00`; if
  that reference is a grayscale camera and the rig has an RGB one, the RGB one. A reference that is not a camera falls
  back to the rig's first camera with a video. A dataset may name another camera. `source_camera` records the video's
  entity path.
- **Video size**: the source scaled to fit inside 480x270, keeping its aspect, each side rounded to even; no padding
  (padding would widen the frustum). `width` and `height` record the size. The scaled pinhole's intrinsics and the 2D
  children's positions take the same scale.
- **Copies** are exactly what the dataset's table card shows, at full rate inside the window, each at its own path below
  `/preview`, so the card's view origins, content rules and overrides move by one prefix. Transform frames move with
  them: `tf#/<path>` becomes `tf#/preview/<path>`. Only the source camera's video is re-encoded, and a static mesh over
  `MESH_TRIANGLES` (an environment mesh) is copied decimated. A preview that comes out large (a few MB) from per-frame
  content is fixed in the dataset's card (a skeleton instead of a per-frame mesh), not in this layer.
- The layer writes no `RecordingInfo` and no segment property other than its own `preview` group: a second
  `RecordingInfo` would collide with the base's when layers are stacked.

## 17. 3D boxes *(first writer: dataforge / ARKitScenes)*

Oriented boxes in the world frame: the furniture and objects a source annotated in a scene.

**Layout:**

```
/world/gt/boxes                 Boxes3D (static) + AnyValues{instance_id}: every shipped box of the scene
/world/pred/<name>/boxes        Boxes3D: a method's boxes (static or temporal), same layout
```

- One entity holds every box of the segment: `centers` and `half_sizes` in metres, `quaternions` (xyzw, a proper
  rotation; each box turns about its own centre), and `labels`, the source's category string per box. `class_ids`
  are optional; when present they come from the root `AnnotationContext` (§6.8). Boxes are static and share one
  cadence, so §13's one-entity-per-label reason does not apply, and one entity keeps the catalog schema narrow (an
  entity per box widens it and slows registration).
- Identity: a static `AnyValues` `instance_id` (a list of strings, one per box, in box order) on the same entity holds
  the source's own id verbatim. A reader matches boxes across layers by `instance_id`, never by index.
- A scene the source annotated with no boxes gets an empty static batch.
- Provenance (source file, annotation version) goes in static `AnyValues` on the entity. Boxes we estimate go under
  `/world/pred/<name>/boxes` (§3, Layers versus paths).

## 18. Video pointer *(first writer: dataforge / GSI RoboCap-10k in place)*

A segment whose videos stay in a source rrd we never modify (registered as its own layer) points at them instead of
copying them.

```
/world/rig_NN/cam_MM/pinhole/video   VideoFrameReference (no VideoStream): video_reference = the source's stream entity
                                     (static), a timestamp per frame (offset from the stream's first sample)
                                     + AnyValues{video_time_clock, frame_index_clock} (static): the source's names
                                       for our clocks
```

- The target stream has only the source's clocks, so every layer of the segment also carries them, and readers index
  video and labels on them together: `simplecv.catalog_video_reader.dataset_clock` gives the timeline, `video_source`
  the stream entity. Every pointer of a dataset names the same clocks.
- A camera with a pointer is a video camera (`simplecv.catalog_rig_layout`, `VIDEO_POINTER`).
- 2D labels under the pinhole may carry a `CoordinateFrame` into the source image's frame (`tf#<source entity>`), so a
  view of the source video draws them; both pinholes must be the same lens.

These additive sections retain `exoego:v2`. An incompatible change to existing
paths or meanings must increment the schema version and update this document.
