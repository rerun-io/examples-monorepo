# Local gauss-surf layers

From `packages/live-splat`, use the installed `live-splat-dev` environment.
Set `id` to the video ID, `bundle` to the training metadata directory, and
`ply` to the trained INRIA PLY.

```bash
export CARGO_TARGET_DIR=/home/pablo/.cache/cargo-targets/gs10x-live-splat
pixi run --frozen -e live-splat-dev cargo build --release -p live-splat-cli
flock -x /tmp/gpu-5090.lock "$CARGO_TARGET_DIR/release/live-splat" gauss-surf-publish \
  --video-id "$id" --ply "$ply" --cameras "$bundle/cameras_all.json" \
  --reference "$promptda" --reference "$ultrawide_depth" --reference "$ultrawide_normals" \
  --output /tmp/gauss-surf
```

The three reference arguments are local RRD paths. Omit them to skip
comparisons. The writer creates `<output>/{splat,splat_depth,splat_triage}/<video-id>.rrd`.
It replaces existing files of those names after all three layers finish.
The caller handles catalog registration. The default static layer uses SOG v2
with a Gaussian preview. Use `--raw` for the full Gaussian archetype.
The export keeps opacity logits at or above `-ln(254)`. The renderer uses
the complete trained scene.

The CLI prints JSON. `total_seconds` includes input loading and reference
decode. `publication.wall_seconds` includes GPU setup. The grid and splat
writers overlap. `render_readback_seconds` sums the time inside the render
calls, including transfer to mapped buffers. Missing metrics are null. The diagnostic count follows
the rectified RGB timestamps when depth and normals are present.

In Rust, use `live_splat_core::gauss_surf_publish::publish_splats` for live
Brush splats or `publish` for CPU `SplatData`. Pass the full camera manifest
from `load_render_cameras` and optional `References::load` results.
For training, `load_bundle` reads `transforms.json` and the five local
RRDs listed below. It returns frames in manifest order, normals in the
same order at their source resolution, and a colored mesh seed. Training
samples PromptDA at or before each wide RGB timestamp. Publication
compares depth only at exact reference times.

## Verification

```bash
export CARGO_TARGET_DIR=/home/pablo/.cache/cargo-targets/gs10x-live-splat
export GAUSS_SURF_BUNDLE="$bundle"
export GAUSS_SURF_RRDS="$video_wide:$promptda:$moge_normals:$ultrawide_depth:$ultrawide_normals"
pixi run --frozen -e live-splat-dev cargo clippy --workspace --all-targets -- -D warnings
pixi run --frozen -e live-splat-dev cargo test --release --workspace --no-run
pixi run --frozen -e live-splat-dev cargo test --release -p live-splat-core gauss_surf_publish
pixi run --frozen -e live-splat-dev cargo test --release -p live-splat-core benchmark_grid -- --ignored --nocapture
pixi run --frozen -e live-splat-dev cargo test --release -p live-splat-core benchmark_sog -- --ignored --nocapture
pixi run --frozen -e live-splat-dev cargo test --release -p live-splat-core benchmark_local_bundle -- --ignored --nocapture
flock -x /tmp/gpu-5090.lock pixi run --frozen -e live-splat-dev cargo test --release -p live-splat-core tangent_plane_rdf -- --ignored --nocapture
```

The grid benchmark repeats two synthetic surfaces across 651 wide and
651 rectified ultrawide frames. It times buffer copies, PNG and JPEG
compression, and RRD writes through flush. It excludes rendering, reference
decoding, error maps, and SOG. Use the CLI to time a complete publication.
