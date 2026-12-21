# arkitscenes-download

The ARKitScenes download and ingest moved to dataforge: `dataforge-download arkitscenes`, `dataforge-convert arkitscenes`,
`dataforge-register arkitscenes` write and register the `base`, `video_wide`, `video_ultrawide`, `depth` and `gt` layers of the catalog dataset
`dataforge.full.arkitscenes` (segments `arkitscenes__<video_id>`); see
[`packages/dataforge/docs/arkitscenes.md`](../dataforge/docs/arkitscenes.md). Its blueprints, including the layouts for
the layers other packages add ("with CA-1M", "with PromptDA", "with gauss-surf"), are the dataforge dataset's.

What stays here:

- the CA-1M laser ground-truth tool (`arkitscenes_download/ca1m/`), which adds the `gt_poses` and `gt_depth` layers;
- the GT-clean sub-dataset tool (`arkitscenes_download/subdataset.py`);
- the layer contract that prompt-da, gauss-surf and zipdepth share (`arkitscenes_download/paths.py`: entity paths,
  layer names, ids) and their catalog helpers (`cells.py`, `timestamps.py`, `layer_batch.py`). Those environments do not
  install dataforge, so `paths.py` restates dataforge's names.

## Laser ground truth (CA-1M) and provenance

| layer | provenance | ground truth? |
|---|---|---|
| `depth` (`cam_02`) | on-device ARKit depth + confidence | no — device estimate |
| `gt`: `/world/gt/env_mesh` | ARKit mesh, reconstructed from device depth | no — device estimate |
| `gt`: `/world/gt/boxes` | human-annotated 3DOD boxes (on the ARKit mesh) | labels yes, geometry approximate |
| `gt_poses` | per-frame camera poses registered to the FARO laser scan | **yes** |
| `gt_depth` | 512×384 depth rendered from the FARO scan, per-frame `K` | **yes** |

`gt_poses`/`gt_depth` come from Apple's [CA-1M release](https://github.com/apple/ml-cubifyanything). The tool reads each
capture's dataforge `base` layer (the clock epoch and `world_T_rig`) from `--dataset-root`, a layer-major dataforge output
root (`DATAFORGE_OUTPUT_ROOT`), and writes `<output>/gt_poses/arkitscenes__<video_id>.rrd` and
`<output>/gt_depth/arkitscenes__<video_id>.rrd`:

```bash
pixi run -e arkitscenes-download arkitscenes-download-ca1m --output $DATAFORGE_OUTPUT_ROOT --dataset-root $DATAFORGE_OUTPUT_ROOT
```

`dataforge-register arkitscenes` registers only dataforge's own layers; register the two CA-1M layers yourself
(`DatasetEntry.register(uris, layer_name="gt_poses")`, the same for `gt_depth`).

Facts that shape consumption:

- **Coverage is partial by construction.** CA-1M covers ~61% of the original
  captures (only those whose laser registration succeeded), and within a capture
  the GT frames can start late, end early, or have interior holes (e.g.
  `42898570` has no GT for its first 16.4 s). Per-capture coverage and quality
  ship as typed `property:gt_poses:*` segment-table columns (`start_s`, `end_s`,
  `max_interior_gap_s`, `umeyama_rms_m`, `provenance`). A capture without the
  `gt_*` layers has no laser GT — that absence is the intended marker.
- **GT is ~10 Hz** (the hi-res frame grid) on the shared `video_time` timeline;
  the 60 Hz device streams simply coexist with it.
- **Frames are already upright** in CA-1M; the tool applies no rotation.
- **Coordinate frames:** CA-1M poses live in the FARO venue frame. A per-capture
  rigid Umeyama fit (residual in `property:gt_poses:umeyama_rms_m`) connects them to
  the ARKit `/world` via a static transform on its own node, `/world/gt/laser`, so the ARKit mesh and boxes stay put.
- **GT-clean sub-dataset:** `pixi run -e arkitscenes-download arkitscenes-download-gt-subdataset`
  derives `dataforge.full.arkitscenes-gt-clean` — only captures with laser GT whose largest
  interior gap is ≤ 1 s — by re-registering the same RRD storage and the source's blueprints
  (no copying, ~1 s). The in-memory catalog drops it on server restart; re-run
  after re-registering the source dataset.
- **License:** CA-1M data is **CC BY-NC-ND 4.0** — internal research use only;
  do **not** publicly redistribute RRDs derived from it. The original
  ARKitScenes-derived layers keep the far more permissive
  [ARKitScenes license](https://github.com/apple/ARKitScenes/blob/main/LICENSE).

### TODO

- **FARO-based regeneration of `gt_poses`/`gt_depth`** (unblocks public
  redistribution): the released FARO scans registered scanner-to-scanner only;
  the camera→FARO transform was never published
  ([ARKitScenes#41](https://github.com/apple/ARKitScenes/issues/41)), so this
  means reimplementing Apple's registration pipeline (synthetic laser views,
  feature matching, PnP/RANSAC, photometric refinement). Same layer names,
  different provenance.
- **Better mesh:** TSDF-fuse the laser `gt_depth` into a true GT mesh
  (the env mesh is a device product).
- **RGB under the GT camera:** blocked on
  [rerun#10422](https://github.com/rerun-io/rerun/issues/10422)
  (`VideoFrameReference` cannot reference a `VideoStream`).
