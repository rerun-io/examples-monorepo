# Rerun patch (a viewer fix such as AV1 on Linux arm64)

1. Pick the list in `canonical_viewer/apis/prepare_rerun.py`: `RERUN_PATCHES` (the Rerun tree), `PATCHED_CRATES`
   (a crates.io crate, plus its `[patch.crates-io]` redirect in `rust/Cargo.toml`) or `PATCHED_GIT_CRATES` (a git
   crate). `tests/test_prepare_rerun.py` enforces the file names.
2. Past about 100 lines (README "Kinds of viewer change"), ask Pablo whether it is logic that belongs in an
   extension. The approved exceptions: the proxy slow-reader patch and the three catalog index memory patches
   (README "Rerun patches", TODO).
3. Write its red-then-green test (models: `tests/test_shader_paths.py`, `tests/test_proxy_slow_reader.py`).
4. Prove it on the platform it fixes: the arm64 AV1 patch decodes a fixture on Linux arm64. An x86 gate or a phone
   screenshot runs other code.
5. The AV1 and proxy patches are shared with `ai-demos:.github/rerun-source-build/`, which builds them into its
   `rerun-sdk` wheels. Keep both copies byte-identical.
6. Add the README "Rerun patches" row with its "Drop when".

Done: the test is red without the patch and green with it, on the target platform; stock parity passes; the README
row exists.
