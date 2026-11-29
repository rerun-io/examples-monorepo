# Rollback

Old builds stay on the channel and old web folders on the NAS; nothing deletes them. Revert each surface to the
exact earlier artifact:

1. Web: the installer takes a custom name only with `--from-dir`. Use the build directory kept at release, or copy
   the served folder back from the NAS (it holds the raw `npm/re_viewer_bg.wasm`, `re_viewer.js` and `index.js` that
   `read_build()` needs; not yet exercised), then from agent-fleet
   `pixi run python -m scripts.rerun_viewer_install <previous-name> --from-dir <dir> --canonical`.
   Check the served `versions.json` and the wasm hash against the previous `SHA256SUMS`.
2. Monorepo: revert the pin PR (both `build` strings).
3. Fleet: set the previous build string, sync, read the host records (release.md step 6).
4. ai-demos: nothing, once every consumer pins a build. Publishing old source under a higher build number is
   Pablo's decision.

Done: the four states (release.md) show the earlier build, and an unpinned page renders extension data.
