# Rerun version bump

`gradio-rerun-canonical` requires `rerun-sdk ==<version>` and `common` pins both exactly, so the SDK pin cannot
move first, and merging the source before its packages exist deadlocks. Pablo agrees to this order once:

1. Push a bump branch, so its commit `B` is public. Do AGENTS.md "To bump" (under "Testing Rerun builds") with every
   patch re-exported and renamed for the tag ([patch.md](patch.md)). Its step 2 stops at the `recipes/gradio-rerun-src`
   edits: building and publishing the wheel there is the retired release-asset flow, replaced by steps 2-4 here.
   Every gate is green except the Gradio solve. Check the private Rerun values an extension copies:
   `packages/lens-viewer/src/image3d.rs` `video_player_id_at_cursor` must match `re_view_spatial`'s `video_stream_id`
   with `AT_TIME_CURSOR_SALT` (video visualizer), or each lens video gets a second decoder.
2. The candidate package proof ([../release.md](../release.md)) at `B`.
3. ai-demos PR: both recipes at `commit: B`, `version` = the new tag, build numbers 0, the npm hash, and
   `.github/rerun-source-build/`. Merge, then release.md steps 3-4.
4. On the bump branch: move the Gradio pins to the new builds, re-lock, and merge with a merge commit, so `B` stays
   reachable and its archive valid.
5. Fleet: the `rerun-canonical` and `rerun-sdk` versions in `agent-fleet:manifests/base.toml`, with build pins.

Done: `B` is an ancestor of main, the channel holds the new builds for every output and subdir, and the four states
(release.md) are recorded.
