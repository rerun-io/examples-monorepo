# Local gauss-surf layers

Build the release `live-splat` CLI via Pixi (from the repo root):

```bash
pixi run -e live-splat --frozen live-splat-build
```

Then publish local `gauss-surf` layers (`splat`, `splat_depth`, `splat_triage`)
from a trained INRIA PLY and camera manifest:

```bash
packages/live-splat/target/release/live-splat gauss-surf-publish \
  --video-id "$id" --ply "$ply" --cameras "$bundle/cameras_all.json" \
  --reference "$promptda" --reference "$ultrawide_depth" --reference "$ultrawide_normals" \
  --output /tmp/gauss-surf
```

The three `--reference` arguments are local RRD paths; omit them to skip
comparison metrics. The writer creates `<output>/{splat,splat_depth,splat_triage}/<video-id>.rrd`
atomically after all three layers finish; the caller handles catalog registration.
The default static layer uses SOG v2 (`SogSplats3D`) with a Gaussian preview;
`--raw` is a debug-only flag for full uncompressed Gaussian rows.
The export keeps opacity logits at or above `-ln(254)`, while GPU plane rendering
uses the complete trained scene.

The CLI prints JSON: `total_seconds` includes PLY and reference loading,
`publication.wall_seconds` includes GPU setup, and `render_readback_seconds`
sums render + mapped-buffer readback time. Missing reference metrics serialize as `null`.

In Rust, use `live_splat_core::gauss_surf_publish::publish_splats` for live
Brush splats or `publish` for CPU `SplatData`, passing `load_render_cameras`
and optional `References::load` results.

## Verification

```bash
pixi run -e live-splat-dev --frozen live-splat-rust-check
pixi run -e live-splat-dev --frozen cargo test --release -p live-splat-core tangent_plane_rdf -- --ignored --nocapture
```
