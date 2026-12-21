# Rerun version bump

`gradio-rerun-canonical` requires `rerun-sdk ==<version>` and `common` pins it exactly beside its `rerun-sdk X.Y.*`
pin, so the SDK pin cannot move to a new series first (`pixi lock` fails on the old `gradio-rerun-canonical`), and
merging the source before its packages exist deadlocks. Pablo agrees to this order once:

1. Drop first: read each README "Rerun patches" row's "Drop when" against the new tag, and delete each patch whose
   condition holds, with its row. Done when every row has been read and no row's condition holds.
2. Push a bump branch, so its commit `B` is public. Do AGENTS.md "To bump" (under "Testing Rerun builds") with every
   remaining patch re-exported and renamed for the tag ([patch.md](patch.md)), and run each row's proof again.
   AGENTS.md's "To bump" step 2 stops at the `recipes/gradio-rerun-src` edits: building and publishing the wheel there
   is the retired release-asset flow, replaced by steps 3-5 here. Re-sync the extensions' copies of Rerun internals:
   diff re_renderer's `src/renderer/depth_cloud.rs` and `shader/depth_cloud.wgsl` between the old and the new tag, and
   port every change into depth-video-viewer's `src/color_cloud.rs` and `shader/color_depth_cloud.wgsl` (the UBO
   layout, bind groups, pipelines, and the shaded, picking and outline passes). Done when the copies differ from the new
   tag's files only by the colour texture. The depth-video goldens do not prove this: they check the shaded pass (the
   colours, and the same coverage as a stock cloud), not picking or outlines. Every gate is green except the Gradio
   solve.
3. The candidate package proof ([../release.md](../release.md)) at `B`.
4. ai-demos PR: both recipes at `commit: B`, `version` = the new tag, build numbers 0, the npm hash, and
   `.github/rerun-source-build/`. Merge, then release.md steps 3-4.
5. On the bump branch: move the Gradio pins to the new builds, re-lock, and merge with a merge commit, so `B` stays
   reachable and its archive valid.
6. Fleet: the `rerun-canonical` and `rerun-sdk` versions in `agent-fleet:manifests/base.toml`, with build pins.

Done: `B` is an ancestor of main, the channel holds the new builds for every output and subdir, and the four states
(release.md) are recorded.
