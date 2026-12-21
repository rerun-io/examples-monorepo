# Monado SLAM Datasets: what was measured, and what was decided

![Monado SLAM: the headset path, four grey cameras, IMU and magnetometer plots](media/datasets/msd.webp)

*`msd-g2__MGO_others__MGO01_low_light` at mid-sequence: the ground-truth path (top left), the rig that follows it
(bottom left), the four grey cameras (right), gyroscope, accelerometer and magnetometer (bottom).*

The [README](../README.md#monado-slam-datasets-msd) says how to run the converter
and what comes out. This note is the other half: the claims the converter makes
about a corpus that does not document itself, the evidence behind each, and the
format decisions that are not obvious from the code. Nothing here is repeated in
the README or in `datasets/msd.py` — that module's docstring covers the raw
layout and the invariants, and the constants it defines carry the one-line
version of each answer.

Upstream is [`collabora/monado-slam-datasets`](https://huggingface.co/datasets/collabora/monado-slam-datasets)
(CC-BY 4.0): three VR headsets, ~350 GB of per-sequence zips holding PNG frames
plus EuRoC-style csv sensor logs.

## Raw inventory

Paths in a sequence archive are members under `<SEQ>/mav0/`. The other paths hang off `M_monado_datasets/` and
`M_monado_datasets/<device_dir>/`. The converter reads the archives of six collections: `MIO_others`, `MIPB_beat_saber`,
`MIPP_pistol_whip` and `MIPT_thrill_of_the_fight` (Index), `MGO_others` (G2) and `MOO_others` (Odyssey+). The rig is
`/world/rig_00`; the base layer holds the sensors and the gt layer holds the ground truth.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `{MIO_others,MIPB_beat_saber,MIPP_pistol_whip,MIPT_thrill_of_the_fight,MGO_others,MOO_others}/<SEQ>.zip`, multi-volume `{MGO_others,MOO_others,MIPB_beat_saber}/<SEQ>.z<NN>`: `cam<N>/data/<ts>.png` grayscale frames; Index 2 × 960×960, G2 4 × 640×480, Odyssey+ 2 × 640×480 | Index ~54 Hz, G2 and Odyssey+ ~30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_<NN>/pinhole/video`; frames turned upright by `image_rotation_cw_deg` (G2 only); `dataforge-convert` deletes the archive after the encode (`--keep-raw` keeps it) |
| ✅ | `cam<N>/data.csv`: frame timestamp and file name | per frame | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | Sample times of each video on `video_time` (device clock minus `start_time_ns`); the file order is the frame order |
| ❌ | `cam<N>/data.extra.csv`: aligned, original and host timestamps | per frame | — | — | Only `data.csv` is read; its timestamp is already the aligned one |
| ✅ | `imu0/data.csv`: gyro (rad/s) and accelerometer (m/s²) | ~1 kHz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/imu_00/{gyro,accel}`; the node carries an identity `rig_T_imu` (the rig frame is the IMU frame) and `name`/`kind` tags |
| ❌ | `imu0/data.raw.csv`: the same channels before calibration | ~1 kHz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Only the calibrated `data.csv` is read |
| ❌ | `imu0/data.extra.csv`, `mag0/data.extra.csv`: host timestamps | per sample | — | — | Host-clock receive times; the converter uses only the device clock |
| ✅ | `mag0/data.csv`: 3-axis field, unlabelled sensor units (G2 and Odyssey+ only) | 50 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Arrows3D` · `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/mag_00/field` in sensor units; `/heading`, the field normalized to 0.15 m arrows; the node carries an identity `rig_T_mag` and `name`/`kind` tags |
| ❌ | `mag0/data.raw.csv`: the field before calibration | 50 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Only `data.csv` is read |
| ✅ | `gt/data.csv`: position (m) and quaternion (wxyz) of the IMU in the world | ~1 kHz | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · `LineStrips3D` · `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `world_T_rig` on `/world/rig_00`, every pose; `/world/runs/gt/trajectory` (one pose per frame) and `/world/runs/gt/trail`; root `ViewCoordinates` from the device's measured up axis; `property:gt:*` (pose count, repaired quaternions, up-axis check); copied verbatim to the `gt.csv` sidecar |
| ❌ | `gt/data.raw.csv`: Lighthouse or MoCap poses before time alignment | ~1 kHz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | On the tracker's clock and frame; `data.csv` is the aligned copy |
| ⚠️ | `extras/calibration.json`: basalt `T_imu_cam`, intrinsics (`kb4` or `pinhole-radtan8`), resolution, IMU noise and bias | static | base, sensor_metadata | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_<NN>` (`rig_T_cam`) and `/pinhole`, rolled with the frames; node tags `camera_model`, `distortion_valid_radius` (`rpmax`), `image_rotation_cw_deg`. `sensor_metadata`: the noise and bias-walk std and `imu_update_rate` as `ImuCalibration` on `/world/rig_00/imu_00`, with a zero `ImuTimeShift`. Left out: `calib_accel_bias`, `calib_gyro_bias`, `cam_time_offset_ns`, `vignette` |
| ❌ | `extras/calibration.{factory,kb4,raw,rt8}.json`, `extras/calibration.yaml`, `extras/calibration.{kb4,rt8}.yaml` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) | Other camera models, the factory and raw calibrations, and YAML copies; each device keeps one calibration |
| ❌ | `extras/factory.json`: the headset's factory calibration dump | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) | Superseded by `calibration.json` |
| ❌ | `extras/mocap_calibration.json` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Tracker-to-IMU alignment; `gt/data.csv` is already aligned |
| ❌ | `other_calibrations/calibration<N>.json`, `other_calibrations/mocap_calibration<N>.json`, `other_calibrations/README.md`, `camcalib<N>.results/calibration.json`, `imucalib<N>.results/calibration.json`, `imucalib<N>.results/mocap_calibration.json`, `results.<SEQ>/calibration.json`, `results.<SEQ>/mocap_calibration.json` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Results of the separate calibration runs; the device's chosen `calibration.json` is used |
| ❌ | `{MIC_calibration,MGC_calibration,MOC_calibration}/<SEQ>.zip`: camera, IMU, magnetometer and static-IMU calibration recordings, same `mav0` members | as above | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Not in any device's collection list: they are calibration captures, not SLAM sequences |
| ❌ | `other_datasets/<SEQ>.zip` (`MOX01_low_light`), `other_datasets/README.md` | as above | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | An extra Odyssey+ capture outside `MOO_others`; not converted |
| ❌ | `previews/<SEQ>.webm`, `previews/overview.webm` | video | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Low-resolution previews of the frames the converter encodes itself |
| ❌ | `extras/aprilgrid_6x6.json`, `MOC_calibration/aprilgrid_6x6.json`, `calibration-target/target.pdf`, `calibration-target/README.md` | static | — | — | The calibration target; no sequence shows it in use |
| ❌ | `extras/time_alignment.md`, `README.md` (repository, device and collection levels), `extras/cover.png`, `extras/wmr2bslt_calib.py` | static | — | — | Documentation, a cover image and the factory-to-basalt conversion script |
| ❌ | `.gitattributes`, `.gitignore`, `.vscode/ltex.dictionary.en-US.txt` | static | — | — | Repository housekeeping |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` are node tags and properties only. The
static IMU biases (`calib_accel_bias`, `calib_gyro_bias`) are not logged.

## The world up axis is measured, not documented

MSD states no world axes at all. The Index's ground truth comes from SteamVR
Lighthouse; the G2's and the Odyssey+'s from a MoCap rig with no documented
convention. Gravity settles it: an accelerometer at rest measures the *reaction*
to gravity, so its reading points **up**, and rotating the first samples into the
world with the ground truth's own orientation (`world_R_rig @ a_rig`) and
averaging gives a vector along the world's up axis. `measured_world_up` does
exactly that over `MEASURED_UP_WINDOW_NS` (2 s), because a headset is typically
still at the start of a capture and the mean gets noisier the longer the window.

Measured on each device's `*09_short_1_updown` sequence:

| device | axis | fraction of \|g\| | ground truth from |
| --- | --- | --- | --- |
| `index` | `+y` | 0.96 | SteamVR Lighthouse |
| `g2` | `+y` | 0.98 | undocumented MoCap |
| `odyssey` | `+y` | 0.93 | undocumented MoCap |

All three therefore state `RIGHT_HAND_Y_UP` (`RUB`) at the root of their `gt`
layer. The measurement is **not** a restatement of the raw samples: over the
Index's window the accelerometer's own mean points along the headset's `-x`, and
only the gt rotation (123–142° from identity there) turns it into world `+y`.

The answer is fixed per device in `MSD_DEVICES` rather than applied per sequence,
because every rrd of a device must carry the same root `ViewCoordinates` — and
because `register` builds a device's default blueprint from the registry alone,
with no sequence on disk. Every `convert` re-measures its own sequence, records
`measured_up` and `measured_up_fraction` in the `gt` properties, and **warns** on
a disagreement instead of silently reorienting one rrd out of step with the rest.

## The follow frame comes from the baseline, not from image-up

`follow_frame` derives a headset's forward and up from its front stereo pair:
forward is the mean optical axis (camera `+z` in RDF, averaged to cancel each
camera's slight outward yaw), and up is `right × forward` with `right`
Gram-Schmidt'd off the pair's **baseline**.

The baseline and not image-up, because the G2 mounts all four of its cameras
rolled a quarter turn: its image-up is rig `+x` while its up is rig `-y`. Up from
image-up matches the baseline within about a degree on the Index and the
Odyssey+, and is 90° out on the G2. Two independent checks agree with the
baseline answer on every device — the raw accelerometer mean points the same way,
and it puts the G2's front pair 15.6° *below* the horizon and the Odyssey+'s
21.3° below, which is where tracking cameras are aimed.

Derived on the real `calibration.json` files (2026-09-06), and then written down
as each device's `follow`, for the same registry reason as the up axis. The
checked-in fixtures under `tests/fixtures/msd/` are verbatim copies of those
files, so `test_msd` re-derives the pair and holds the constants to 0.05°;
`convert` re-derives it per sequence and warns past `FOLLOW_FRAME_TOLERANCE_DEG`
(5°).

## Frames are encoded upright

The mounting roll above is not only a hazard for the follow frame: it is what a
viewer shows. Encoded as read out, all four G2 panes show the room lying on its
side. So **frames are encoded upright**: each camera is rotated by the quarter
turn that aligns image-up with the headset up, and its calibration is rotated
with it; the turn is stored as `image_rotation_cw_deg` on the camera node.

It is one uniform rule over every camera of every device, not a G2 flag. Both
directions come out of the same `calibration.json` — image-up is camera `-y`
carried into the rig frame (RDF puts `+y` down) and the headset's up is
`follow_frame`'s — and the turn is whichever of the four brings them closest.
A camera already upright therefore answers **zero** turns and passes through
untouched, which is what a flag would have had to promise and this derives:

| device | `image_rotation_cw_deg` per camera |
| --- | --- |
| `index` | none, none |
| `g2` | 90, 90, 270, 270 |
| `odyssey` | none, none |

The G2's front pair (`cam0`/`cam1`) and its sideways pair (`cam2`/`cam3`) roll
opposite ways, which is the other reason this is per camera. The key is omitted
rather than logged as `0` where there was no turn: a `0` would state a decision
where none was needed.

Rolling the calibration with the pixels is exact — a roll spins the sensor about
its own optical axis, so nothing is resampled. `basalt.rotate_camera_cw` swaps
`fx`/`fy`, sends the principal point to `(cx', cy') = ((height - 1) - cy, cx)`
where the pixel map `(u', v') = ((height - 1) - v, u)` sends it, and swaps
radtan8's tangential pair to `p1' = p2`, `p2' = -p1`; every radial term and
`rpmax` are invariant, because a roll leaves each point's radius alone. That is
checked rather than argued: `test_basalt` projects points through OpenCV with the
original model, moves the pixels the way the rotation moves them, and compares
against projecting the same points in the rotated camera's frame with the
rotated model — both camera models, all three turns, every real fixture camera,
agreeing to 1.1e-13 px. `test_encoding` pins ffmpeg's `transpose` to
`np.rot90(frame, k=-k)`, which is the same clockwise the remap was derived
against.

The follow frame and the world up axis are unaffected, and that is not a
coincidence to be re-derived per device: `follow_frame` reads the mean optical
axis and the baseline, and a roll moves neither.

## Format decisions

**One clock, no resampling.** Every csv timestamp is nanoseconds on one monotonic
device clock (values around 1e13, not a Unix epoch). `video_time` is that clock
minus `t0`, and `t0` is the earliest sample of **any** stream *including* `gt` —
the two layers must share an origin, and the gt file is usually the earliest
stream. `duration_ns` is deliberately **not** bounded by gt: it describes the
sensor layer. Nothing anywhere is resampled.

**`rig_T_cam` needs no inversion.** basalt's `T_imu_cam` is the camera's pose in
the IMU frame, and MSD's rig frame *is* the IMU frame, so the rig node states
`reference = "imu_00"` and the calibration's pose goes in as-is. (simplecv's
RoboCap loader is one inversion away: Kalibr writes the inverse `T_cam_imu`.)

**Both camera models are kept as upstream ships them** — `kb4` on the Index, the
`pinhole-radtan8` rational model on the G2 and Odyssey+ — so each camera node
states its `camera_model` and a radtan8 camera also carries `rpmax` as
`distortion_valid_radius`. `rpmax` is validated as **present**, never defaulted:
the Odyssey+ really writes `"rpmax": 0.0`, which is a claim, whereas a missing
key is a truncated file, and a zero default would make the two the same thing.

**The trail is segments, not dots.** The recent-motion trail is one two-point
`LineStrips3D` per pose — the step that reached it — with a 3 ui-point stroke,
because a metric-radius `Points3D` trail read as a string of scattered balls: at
the archive's ~1 kHz a dot wide enough to see is wider than the gap between
samples. The first pose gets a zero-length segment so the trail has exactly as
many rows as the pose track it trails, and the Follow view keeps the full
trajectory as thin dim context underneath rather than hiding it.

**A repaired quaternion is not a dropout.** A `gt` row whose quaternion is not
unit-norm (upstream writes `0 0 0 0`) breaks the rotation chain from that row on,
so every child frustum of the rig stops tracking. The repair is per-row: identity
rotation, translation untouched, and the count reported as `num_sanitized` rather
than hidden — the same fix slam-evals settled on for ROVER-T265. This is a
**source-side** repair and is distinct from an emitted NaN dropout (exoego:v2 §2),
which hides the rig for a frame; MSD emits none.

**Only `data.csv` is read.** Where a stream also ships `data.raw.csv` /
`data.extra.csv` siblings, those are ignored.

**Three sequences are Info-ZIP multi-volume sets** (`.z01 … .zip`) — the
`*_long_session` archives of all three headsets — which Python's `zipfile` cannot
read at all: it opens the closing volume, whose central directory is intact, then
fails on the first member spanning a boundary. Those go through the `7zz` CLI (the
conda-forge `7zip` package), one directory extracted at a time, so peak scratch
is one camera's PNGs rather than the whole sequence.

**One dataset per device.** A catalog dataset holds one default blueprint, hence
one camera layout, and the three headsets have two, four and two cameras — so
`--device` picks the corpus *and* the catalog dataset.
