# dataforge

dataforge turns each source dataset into **layered segments** on a Rerun catalog: one segment per sequence, one rrd
per layer, the layers stacked by a shared recording id. Commands, environments and the per-dataset steps are in
[README.md](README.md) ("Run it"); each dataset's own notes are in [docs/](docs/) (index: [docs/datasets.md](docs/datasets.md)).
Gate a change with `pixi run -e dataforge-dev gate` (root `AGENTS.md`, "CI").

## The exoego v2 layout

Every reader in the monorepo (handtrack loaders, colsfm, slam-rs, the shared blueprints) finds data by fixed paths:
`/world/rig_NN/cam_MM/pinhole/video` for a camera's video, RDF cameras under `/world/rig_NN/cam_MM/pinhole`, and the
`video_time` / `frame_index` timelines. The spec is [exoego_schema.md](../simplecv/docs/exoego_schema.md); the path
builders are [dataforge/schema.py](dataforge/schema.py). Write paths through `schema`, so a reader never needs a
per-dataset path table.

## Ingest, post-process, view

- **Ingest** is a faithful conversion: `base` plus the layers of [the layer rule](README.md#the-layer-rule). A layer
  that re-renders shipped numbers stays under `gt`.
- **Post-processing** that changes numbers or adds model output is a new layer under `/world/pred/<method>/...`,
  mirroring `gt` (exoego_schema.md §3, "Layers versus paths"). A shipped stream is never edited in place.
- **View** is the blueprints (`default_blueprint`, `table_blueprint`) and the optional preview layer (exoego_schema.md
  §16); they show layers and change no data.
- Settings, fit parameters and errors go into the layer itself (properties, the `run_<layer>` record), never a JSON
  sidecar beside it.

## The copy route (every dataset but GSI)

`dataforge-convert` reads the raw source and copies it into `base` (videos included) plus derived layers, then deletes
the raw files it downloaded. `base` is the one layer that reads the raw source.

## The special case: in place (GSI RoboCap-10k only)

Use it for a large public source that is already a Rerun rrd we host and must never modify. GSI's episode rrd stays
byte for byte and registers as its own layer, `gsi` (`DataforgeDataset.source_layer`, `source_uri`;
`registration.register_sources`). Everything else is ours:

- `base` = the rig in exoego v2 (pinholes, `rig_T_cam`, rig pose, path) **without video**, plus per camera
  (`dataforge/gsi/layers.py`, `write_video_pointers`):
  - a `VideoFrameReference` at `schema.video_path` → GSI's `/camera/<view>/image`, one row per frame;
  - static `video_time_clock` / `frame_index_clock` naming GSI's clocks (`capture_time`, `frame`);
  - a `CoordinateFrame` link that puts our `coco133_uv_projected` in GSI's image frame.
- Every layer we write also carries GSI's `capture_time` and `frame` (`GsiClocks` through the `layer_chunks` hook):
  GSI's videos have only those, and a reader takes one index for video and labels together.
- Readers follow the pointer and read on the clocks it names (`simplecv.catalog_video_reader.video_source`,
  `dataset_clock`; handtrack `rerun_source.frame_clock`). A dataset without a pointer reads as before.
- The default blueprint opens on `capture_time`, its panes in GSI's image frames.

What breaks when a step is missed:

- no pointer or no GSI clocks on a layer: every video reader finds no samples (colsfm: 0 cameras; DetNet: no rows);
- a property group the source also writes with other column types (GSI's `dense_captions`): the catalog refuses the
  segment. Rename ours (`CAPTIONS_GROUP` = `captions`) and keep every field: source data is never dropped to pass an error;
- raw files deleted after convert: the `gsi` layer has nothing to register. `dataforge-convert` keeps them when
  `source_layer` is set. `dataforge-ingest` holds raw episodes in RAM only and registers the bucket URL, which Rerun DB
  Local cannot read: there, register GSI with `dataforge-register` from a kept raw tree.

Design and measurements: PR #1041; follow-ups (gt → pred, preview, Hub registration by URL) are listed there.
