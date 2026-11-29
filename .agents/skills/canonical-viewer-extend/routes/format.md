# Format: a new archetype, representation or format version

A format is defined by its Python producer; the extension only reads it. Loggers reach other envs as editable PyPI
path deps, so a Python-only change needs no release.

1. State the contract in the producer's module docstring: identifiers, Arrow type and batch shape per field, static
   vs temporal, the timeline, the format version string, and the stock fallback (what a stock viewer draws).
   Models: `depth_video_viewer.log` (built-in component types, static properties, temporal samples) and
   `gsplat_rust_renderer.sog3d` (untyped descriptors plus a `GaussianSplats3D` preview that stock viewers draw).
2. Version: a backward-compatible optional field keeps the version string; any other change gets a new one
   (`sog/2|sog/3`, `asog/1`). Freeze an `.rrd` of the previous version into the extension's golden.
3. Write the golden's fixture with the Python producer and read it through the Rust extension, so one test runs
   both sides of the contract.

Done: the Python-written fixture renders a feature-specific pixel in `rerun-canonical`, the frozen previous-version
fixture still renders, and stock `rerun` draws the declared fallback.
