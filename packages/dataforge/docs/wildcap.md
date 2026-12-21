# WildCap

![WildCap: three ego streams and four exo phones, videos only](media/datasets/wildcap.webp)

*`wildcap-selfcap__2025-11-24_027d8215_ep001` at 61 s: the three ego streams (top) and the four exo phones (bottom);
videos only, no calibration.*

## Source

- In-the-wild footage that the user collects: bare mp4s with no calibration, no metadata and no sync.
- The user assembles the raw tree. `dataforge-download wildcap` only verifies it: each capture must hold at least one
  `*/*/*.mp4`.
- One corpus is one topology family. `--corpus <corpus>` names the catalog dataset `dataforge.<tier>.wildcap-<corpus>`. The default
  root is `data/raw/wildcap-<corpus>`.
- Recording identity: `(wildcap-<corpus>, <capture-name>)`. One capture directory is one segment.
- `--tier smoke|small|<N>gb` (`dataforge.tiers`) lists the captures with the bytes of their mp4s, one group per corpus
  (the tree names no day or device), so smoke takes the three smallest captures. `final_per_raw` is unmeasured (1.0).
- The converter writes the `base` layer only. Each exo video becomes a single-camera rig (`rig_00..`, in stem order).
  All ego videos go on one final rig, named `ego`, as `cam_00..` (in stem order).
- The base layer logs no `Pinhole`, no `ViewCoordinates` and no transforms. Calibration, sync and localization are
  later layers. They log onto the same paths.
- The clock is each file's as-encoded PTS on `video_time`, unshifted. Nothing guarantees that the files are in sync.

## Raw inventory

Paths are relative to a capture directory `<root>/<capture-name>/`.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `exo/*.mp4`: video, one file per static camera | video PTS | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_NN/cam_00/pinhole/video`, remuxed through `Mp4Reader`; the `pinhole` node has no `Pinhole` |
| ✅ | `ego/*.mp4`: video, the streams of one head-mounted device | video PTS | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_<last>/cam_00..NN/pinhole/video`, remuxed through `Mp4Reader` |
| ✅ | File stems and the `exo`/`ego` directory | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Stem as `name` on each `cam_NN`; rig node `name`, `kind`, `num_cameras`, `reference`; capture properties `num_cameras`, `num_frames` |
| ❌ | Same mp4s: audio track, when present | audio rate | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`AssetAudio`* | `Mp4Reader` reads the video track only |
| ❌ | `exo/*.mov`, `ego/*.mov` | video PTS | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Rerun does not support `.mov`; skipped with a warning. Remux to mp4 first |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

A file that is not `.mp4` or `.mov` is ignored without a warning. An unreadable mp4 is skipped with a warning.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` rows hold only names and counts.
