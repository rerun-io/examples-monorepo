# Release (rebuild at the same Rerun version)

ai-demos builds `rerun-canonical` (linux-64, linux-aarch64, osx-arm64) and noarch `gradio-rerun-canonical` from the
public monorepo archive at one pinned `commit`; the recipe edits are in `ai-demos:README.md`, "Canonical viewer".
Track the **four states**: source (ai-demos `commit`), channel (each exact `canonical_<sha7>_<n>` build per subdir),
installed (each lock and host record), rendered (the asset a page or app loaded). A recipe on main proves only the
source.

## Candidate package proof (before any release PR)

It builds candidate commit `C` from tracked files only, as ai-demos will. On linux-64, in an ai-demos checkout, with
`S` an empty scratch directory:

1. `git -C <monorepo> archive C | tar -x -C $S/monorepo-src`; record `C` and the archive's sha256.
2. Copy both canonical recipe directories to `$S/recipes/`; in each, replace the `url:` source with
   `path: $S/monorepo-src` (same `target_directory`), set `commit: C` and an unused build number such as 990.
3. Build both into an empty `$S/out`, without `--skip-existing`, under the runners' memory:
   `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 pixi run rattler-build build -c https://prefix.dev/ai-demos -c conda-forge --variant-config conda_build_config.yaml --target-platform linux-64 --noarch-build-platform linux-64 --no-test --output-dir $S/out --recipe $S/recipes/rerun-canonical --recipe $S/recipes/gradio-rerun-canonical`.
   The build scripts run the release checks (glibc ceiling, kache path scans, bundled-wasm hash).
4. `test -f` both `$S/out/{linux-64,noarch}/<name>-<v>-canonical_<C7>_990.conda`, then
   `rattler-build test -c $S/out -c https://prefix.dev/ai-demos -c conda-forge --package-file <file>` on each.
   `test-canonical-packages` exits 0 when it finds no package, so it cannot be this proof.
5. Install `gradio-rerun-canonical` from `$S/out` into a scratch pixi project and open a recording with splats and
   depth video in a minimal Gradio app (GPU Chrome screenshot).
6. On linux-aarch64, steps 1-4 for `rerun-canonical`; the ai-demos PR's `ubuntu-24.04-arm` job is the fallback.

## Release order

1. Merge the monorepo change with its proofs and the candidate package proof.
2. ai-demos PR: the README edits, `commit` = the merged commit; its CI builds and uploads linux and noarch.
3. osx-arm64 on the Mac mini (ai-demos README, macOS staging); check the channel before you delete the prerelease.
4. Channel, per output and subdir: `pixi search -c https://prefix.dev/ai-demos -p <subdir> <name>`.
5. Monorepo pin PR: the `gradio-rerun-canonical` `build` in `[feature.common]` and `[feature.fdanyone-rerun]`
   together; re-lock on linux-64; `pixi run -e ci --frozen ci`.
6. Fleet: `rerun-canonical = { version = "==<v>", build = "canonical_<sha7>_<n>" }` in
   `agent-fleet:manifests/base.toml`, sync, then read each host's
   `~/.pixi/envs/rerun-canonical/conda-meta/rerun-canonical-*.json`: every build reports the same `--version`.
7. Web: `canonical-viewer-web-build` at the merged commit, then `rerun_viewer_install` (README "Distribution");
   keep `<out>` for [rollback](routes/rollback.md).

Done: the four states recorded for every output, and an unpinned page renders extension data.
