# New platform

1. Add it to every `platforms` list of the canonical and consumer features (an env solves only the intersection).
2. ai-demos: the `skip:` in `recipes/rerun-canonical/recipe.yaml`, and the CI matrix in
   `.github/workflows/build.yml` or the macOS staging allowlist.
3. The C library floor in `packages/canonical-viewer/recipe/variants.yaml`, minding the build traps below.
4. The candidate package proof ([../release.md](../release.md)) for that subdir, on that platform.

Done: the installed package decodes and renders a fixture with extension data on a machine of that platform
(screenshot), and its build's release checks passed.

## Build traps (recipes and build scripts)

- A binary recipe needs `${{ stdlib('c') }}` and the 2.28 sysroot, or it links against the build host's glibc.
- ai-demos' `conda_build_config.yaml` overrides a recipe's `variants.yaml`: the recipe names its sysroot itself.
- kache (`build.rustc-wrapper` in an ancestor `~/.cargo/config.toml`) remaps `file!()`: set `RUSTC_WRAPPER=""` and
  scan the artifacts for `/kache/` and `/proc/self/cwd/src/`.
- A global git-lfs filter breaks `git archive` in a build env: set `GIT_CONFIG_GLOBAL=/dev/null`.
