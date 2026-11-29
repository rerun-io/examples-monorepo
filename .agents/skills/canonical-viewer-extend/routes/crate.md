# New extension crate

Three layouts stage domain packages by name; a crate missing from one builds locally and fails only as a package.

1. Put the crate beside its domain package, exporting `pub const EXTENSION` (contract: `rust/crates/extension`), with
   a path dep on `canonical-viewer-extension`.
2. Register it: the workspace dep in `packages/canonical-viewer/rust/Cargo.toml`, the app dep in
   `rust/crates/app/Cargo.toml`, one entry in `EXTENSIONS`.
3. A Rerun crate the extension names for the first time gets its `[patch]` redirect in `rust/Cargo.toml`.
4. Add the crate's directory to the staged layouts: the `source:` list of
   `packages/canonical-viewer/recipe/recipe.yaml`, `recipes/gradio-rerun-src/recipe.yaml`, and the link loop in
   `ai-demos:recipes/gradio-rerun-canonical/build.sh`.
5. Refresh every Cargo lock the crate reaches.
6. Add its README "Extensions" row and golden.

Done: native and wasm builds pass with `--locked` from an empty target, and the candidate package proof
([../release.md](../release.md)) passes at the commit.
