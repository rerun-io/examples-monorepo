# Rerun patch (a viewer fix such as AV1 on Linux arm64, or a catalog server patch)

1. Pick the list in `canonical_viewer/apis/prepare_rerun.py`: `RERUN_PATCHES` (the Rerun tree), `PATCHED_CRATES`
   (a crates.io crate, plus its `[patch.crates-io]` redirect in `rust/Cargo.toml`) or `PATCHED_GIT_CRATES` (a git
   crate). `tests/test_prepare_rerun.py` enforces the file names.
2. Past 100 added lines (README "Kinds of viewer change"), ask Pablo whether it is logic that belongs in an
   extension. When no extension can hold it (core or server code: a data structure in a store crate, the catalog
   server), it needs an upstream reference, Pablo's approval (an entry in `APPROVED_LARGE_PATCHES`) and the server
   proof of step 4.
3. Write its red-then-green test (models: `tests/test_shader_paths.py`, `tests/test_proxy_slow_reader.py`). A test that
   is Rust inside the patch runs only in the prepared checkout, not in our gate. Run it there and record the run in the
   PR: `cd packages/canonical-viewer/target/patch/rerun-<tag> && pixi run --manifest-path ../../../../../pixi.toml -e
   canonical-viewer --frozen cargo test --locked --target-dir ../../crate-tests -p <crate>`.
4. Prove it on the platform it fixes: the arm64 AV1 patch decodes a fixture on Linux arm64. An x86 gate or a phone
   screenshot runs other code. A patch whose surface is `server` or `both` also passes `tests/test_server_parity.py`
   and a `tools/server_ab.py` run (stock against `rerun-canonical server`); record its numbers in the row.
5. The AV1 and proxy patches are shared with `ai-demos:.github/rerun-source-build/`, which builds them into its
   `rerun-sdk` wheels. Keep both copies byte-identical.
6. Add the README "Rerun patches" row: surface, what, upstream, proof and "Drop when".

Done: the test is red without the patch and green with it, on the target platform; the README row exists. Surface
`viewer` or `both`: stock parity passes. Surface `server` or `both`: `tests/test_server_parity.py` passes, the
`tools/server_ab.py` numbers are in the row, and the run of the patch's own Rust tests is recorded in the PR.
