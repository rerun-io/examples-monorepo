# Visualizer on a stock view, or a new view class

Both go in the extension crate's register function; a new crate also takes [crate.md](crate.md).

## Visualizer on a stock view

1. `app.extend_view_class(<StockView>, |r| r.register_visualizer::<V>())`; model: `register_depth_video` in
   `packages/depth-video-viewer/src/lib.rs`. WGSL goes into re_renderer's virtual filesystem, as gsplat-viewer's
   `renderer.rs` does.
2. Declare each stock fallback the extension replaces in `replaces_fallbacks` (gsplat-viewer `setup.rs`); a
   (view, component) pair has one owner across all extensions.

Done: the mixed-scene golden shows the entity in the stock view beside the other extensions' data.

## New view class

1. `app.add_view_class::<T>(reflection)` with `T: ViewClass + Default` (`App::add_view_class` in the prepared
   `target/patch/rerun-<tag>/` re_viewer).
2. A failed registration only logs, and the viewer starts anyway: prove it with a blueprint that selects the class
   by identifier (rerun-blueprint skill).

Done: a screenshot, native and web, of the entity in a view the blueprint created by class identifier.
