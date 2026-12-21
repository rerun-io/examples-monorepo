# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## What This Is

A **Pixi workspace monorepo** of computer vision projects. Runnable Python projects live in `packages/<name>/` with their modules, CLI tools, and tests; the directory also contains our build-only packages and vendored code. Upstream source built by rattler-build lives in `recipes/<upstream>-src/` (see **Pixi-build packages**). Root-managed dependencies, tasks, and environments live in `pixi.toml`. Runnable packages keep standard Python packaging metadata and package-specific tooling config such as `[tool.ruff]` and `[tool.vulture]` in `pyproject.toml`; Pixi-build packages such as `dpretrieval`, `slam-rs` and the `recipes/` have their own build manifests (see **Pixi-build packages**).

## Environments

Each root-managed runnable package has a prod env (`<name>`) and a dev env (`<name>-dev`, adds ruff, pytest, beartype + pytest-beartype, pyrefly, hypothesis, vulture). The dev env exposes `lint`, `typecheck`, `deadcode`, `tests`, `tests-integration`, `tests-golden`, and `gate` (e.g. `pixi run -e <name>-dev tests`). In package directories that contain a `.envrc`, direnv auto-activates the `*-dev` env when you enter the directory.

The prod env is for long runs: corpus conversions, registrations, full-length captures and training. Beartype runs only under pytest (see **Beartype**): outside pytest, the dev env and the prod env never import it and run code at full speed. Never time or benchmark under beartype.

## Commands

```bash
# With direnv active (cd into a package dir first):
ruff check .        # lint
pytest -q           # test
pyrefly check .     # typecheck

# From repo root (needed for tasks with depends-on chains):
pixi run -e monoprior --frozen monoprior-relative-depth   # runs download + demo
pixi run -e slam-rs-dev --frozen tests
```

Prefer `pixi run --frozen` to skip re-solving deps. Only omit `--frozen` when you've modified dependencies. The dev tasks (`pixi run -e <name>-dev {lint,typecheck,deadcode,tests}`) are the canonical runners — `typecheck` applies the monorepo `pyrefly.toml` plus any per-package baseline, whereas a bare `pyrefly check .` skips the baseline and can surface known false-positives.

### Sharing a Gradio app

Share a running app as a tailnet **HTTPS** URL, never as plain `http://<host>:<port>`. Rerun's web viewer (inside gradio-rerun) needs `crypto.randomUUID`, which browsers give only to HTTPS or localhost pages; over plain HTTP the viewer stays empty.

1. Start the app and read its port from `Running on local URL: http://127.0.0.1:<port>` (apps pick different ports; Gradio moves to the next free one).
2. Serve that port in the foreground and share `https://<machine>.<tailnet>.ts.net:<port>/`:
   ```bash
   tailscale serve --https=<port> http://127.0.0.1:<port>
   ```
3. When done, stop the serve (Ctrl-C) and the app. Never use `--bg`: it persists after you stop.

## CI

GitHub Actions uses hosted runners only. Package dev environments are 4–18 GB,
so CI installs only the small `ci` environment and runs one task: `pixi run -e ci ci`
= Ruff across the repo, the repo-structure tests in `ci/tests`, and `pixi lock --check`
(`ci-lock-check` sets `CONDA_OVERRIDE_CUDA=13.0` itself). The same command reproduces
CI locally; the workflow YAML only checks out, sets up pixi, and runs tasks.

Before merge, authors run `pixi run -e <name>-dev gate` for each affected
package. The shared `gate` task runs `lint`, `typecheck`, `deadcode`, `tests`, and `tests-integration`.
Record the result in the PR body as `Gate: <package>-dev gate on <machine> @ <commit>`.
CI requires a `Gate:` line on non-draft PRs (`ci/check_gate_line.sh`, reads `$PR_BODY`;
locally `pixi run -e ci ci-gate-line`);
include Rerun pixel evidence when the PR changes a view.

Root `ruff.toml` is a fallback for files without a closer Ruff config. Package
`[tool.ruff]` settings take precedence; do not force the root config onto them.

## Testing

Choose tiers by what a test needs, never by how long it takes:

- **Unit** (unmarked): pure logic and synthetic inputs; no GPU, downloaded assets,
  server, device, or network.
- **Integration** (`pytest.mark.integration`): needs a GPU, downloaded asset/model/fixture,
  catalog server or Rerun dataloader, device, or network.
- **Golden** (`pytest.mark.golden`): reference comparisons against stored ground truth,
  accuracy/ATE bands, upstream reference data, or Rerun pixels; implies its assets,
  so do not also mark integration.

Every runnable package registers `integration` and `golden` in its pyproject's
`[tool.pytest.ini_options]` and sets `addopts = "-m 'not integration and not golden'"`.
`tests` runs the default unit lane; `tests-integration` and `tests-golden` select
their markers explicitly (`pixi run -e <name>-dev --frozen <task>`).
`gate` includes integration; run golden separately. `slow`, `slow_cuda`, and
`hardware` are retired markers.

Use module-top `pytest.importorskip("<module>", reason=...)` for imports that only
resolve in a package's specialized env, so every env can collect the unit lane.
When a required asset is absent, integration/golden tests must `pytest.skip`
with a reason naming the asset; keep existing opt-in env-var gates as well as markers.
A catalog server is such an asset: slam-rs reads `SLAM_RS_CATALOG_URL` (default `slam.toml`'s
`catalog_url`) and skips its catalog-backed tests when that server is unreachable.
An import-only `tests/test_import.py` is redundant once a package has real tests; delete it then.
A package whose only test it is keeps it until step 5 gives it a real suite (pytest exits 5 on an
empty selection, which would break `tests` and `gate`).

## Platforms & lockfile

The workspace `platforms` list defines the full platform vocabulary: the plain `linux-64`, `linux-aarch64`, and `osx-arm64` CPU/macOS subdirs plus the named `linux-64-cuda13` and `linux-aarch64-cuda13` platforms, which carry the CUDA 13.0 and glibc 2.35 virtual packages. A feature opts into a platform by listing its plain subdir or named workspace platform. An environment only solves a platform that every one of its features allows. For a `common`-composing package to run on macOS, `common` and `dev` also list `osx-arm64`, with an osx-scoped `pytorch-cpu` (simplecv imports torch at module load).

**Every linux-only feature MUST declare `platforms = ["linux-64", "linux-aarch64"]` explicitly.** Since pixi 0.71 (PR prefix-dev/pixi#6178), a feature that omits `platforms` defaults to the entire workspace list — including `osx-arm64` and the named CUDA platforms. An env's platforms are the intersection of its features' lists, so one omitting feature can demand unintended macOS or CUDA solves; if that demand is unsolvable (CUDA deps like `libcublas`), **every `pixi install -e <any-env>`/`pixi lock` in the whole workspace aborts** on the next lock write. Solvable missing demands get silently solved and added to the lock instead. When adding a feature, copy the `platforms` line from an existing linux-only feature (e.g. `mv-api`).

**Whole-workspace lock generation.** Resolution never needs package Python at build time: every in-repo package exposes static metadata, and anything that would need a build step is vendored or prebuilt instead. What limits a host is pixi's build dispatch, which instantiates every env that contains editable or git PyPI deps on the current machine and picks any of that env's platforms to do so. Every env has a linux-64 lane, so **a linux-64 host regenerates the whole-workspace lock**. A linux-aarch64 host can re-lock changes scoped to envs that have an aarch64 lane; a change to a shared feature (`cuda`, `common`, `dev`) also invalidates the linux-64-only envs and `pixi lock` fails with `build dispatch initialization failed: the environment '<env>' does not support 'linux-aarch64' on this machine`. Re-lock such changes on a linux-64 host: apply the change in a worktree there, run `CONDA_OVERRIDE_CUDA=13.0 pixi lock`, copy `pixi.lock` back, and confirm with `pixi lock --check`. macOS cannot regenerate the full lock for the same reason: linux-only envs cannot exist on osx.

## Pixi-build packages

**Upstream source is a recipe in `recipes/<upstream>-src/`, never a copy in `packages/`** (rules, table and bump
steps: `recipes/README.md`). `packages/` keeps only our code.
A recipe patch only redirects a dependency, fixes the build, or adds a hook upstream lacks; new behaviour and real logic
go in our package (`recipes/README.md`, "Patch or package").

The `recipes/` (`asmk-src`, `brush-src`, `hexels-src`, `mast3r-src`) and our `dpretrieval` and `slam-rs` are built by
the `pixi-build-rattler-build` backend from a `recipe.yaml` beside a `[package]` manifest, and consumed as source
dependencies (`name = { path = "recipes/<name>" }` or `{ path = "packages/<name>" }` inside the workspace;
`name = { git = "<repo>", subdirectory = "packages/<name>" }` from another repo). `pixi lock` only renders the recipe; the compile happens at
`pixi install`. slam-rs is the model for a package with a compiled core and a heavy tooling lane: one
recipe, two `package:` outputs from the same directory (`slam-rs` = the abi3 extension plus the modules
that run on numpy + rerun-sdk; `slam-rs-catalog` = the catalog readers, tracking, evaluation and the
tyro apis, which expect `simplecv`/`dataforge` from the consumer workspace). The `slam-rs-pkg`
environment installs both outputs exactly as an external repo would and `slam-rs-pkg-check` imports
them; run it after touching the recipe or the package layout.
somafit (a Mojo extension) follows the same split: its development, prod and `dataforge-soma-x` environments install it
editable and build the extension with the `_somafit-build` task; only `somafit-pkg` (`somafit-pkg-check`) installs the
recipe's conda package.

Two rules learned the hard way:

- **Development environments keep the editable install.** pixi fingerprints every file under a
  source package's directory and rebuilds the package when any of them changes, so a conda source
  dependency on slam-rs would recompile the Rust core on every Python edit or test run. The `*-dev`
  and prod environments stay on the editable PyPI path dependency plus the `slam-rs-build` task; only
  `slam-rs-pkg` and external consumers use the conda outputs. In a fresh worktree, run
  `pixi run -e slam-rs-dev slam-rs-build` once before a bare `pytest` (the `tests` tasks build it first).
- **No `staging:` output for a path source.** rattler-build keys its multi-output staging cache on the
  rendered source spec, not on the file contents, so after an edit pixi re-runs the recipe and the
  cache hands back the old files. Give every output its own `script:` (the slam-rs catalog output is a
  pip install that deletes the core files) and make sure no file lands in two outputs.

## Architecture

**Beartype** runs only while pytest runs, through the [pytest-beartype](https://github.com/beartype/pytest-beartype)
plugin (the beartype FAQ's answer to "type-check only while running my test suite"). Each runnable package names its
module in `pyproject.toml`:
```toml
[tool.pytest.ini_options]
beartype_packages = ["<module>"]
filterwarnings = ["error::pytest_beartype.roar.PytestBeartypeOptionPackagesWarning"]
```
The plugin installs `beartype.claw` in `pytest_configure`, which runs *after* `tests/conftest.py` loads. A module a
conftest has already imported stays unchecked (beartype's hooks "silently reduce to a noop"), so **`tests/conftest.py`
never imports a workspace package at module level**: import inside the fixture or helper, types under
`if TYPE_CHECKING:` (`ci/tests` checks this, following conftest's sibling helper modules).
Each config also sets `filterwarnings = ["error::pytest_beartype.roar.PytestBeartypeOptionPackagesWarning"]`, so a
package imported before the hook fails the run ("uncheckable by beartype") instead of going unchecked.

Never import beartype in package code: no claw in `__init__.py`, no decorators. Apps, CLIs, demos and benchmarks
run without it in every env. A broad `except Exception` that must let a test-time violation through uses the
lookup below, which never imports beartype (an empty tuple unless beartype is loaded; pyserde loads it for its own checks):
```python
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
```
`PIXI_DEV_MODE=1` means "beartype is on in this process": code that cannot run under it (`torch.compile`, ONNX
export) reads it and stays eager. Only the `tests/conftest.py` of packages that reach such code (monoprior, posekit,
zipdepth, handtrack, slam-rs and their dependents) sets it, with `os.environ.setdefault`.

**Iterate on smoke.** Dataset work (blueprints, download, convert, layers, previews) runs on `--tier smoke`; `small` is the throughput test and `full` the corpus. Tiers: `packages/dataforge/README.md#tiers`.

**`tools/` scripts must be thin shims** — the Tyro `Config` dataclass and `main()` belong in the
package (e.g. `<module>/apis/<name>.py`) so tests can import them and beartype checks them; the
`tools/` script just wires them up.
```python
# tools/apps/<name>.py  — keep it to a few lines
import tyro
from <module>.apis.<name> import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
```

**Typical runnable package structure:**
```
packages/<name>/
  pyproject.toml    # [project], [build-system], [tool.ruff]
  <module>/
    __init__.py
    apis/           # High-level interfaces + Tyro Config/main (beartype-checked under pytest)
    gradio_ui/      # Gradio components (if applicable)
  tools/            # THIN CLI shims over <module>/apis/ (demos/ and apps/ subdirs)
  tests/            # conftest.py: no module-level workspace imports
```

### kornia-staging

`packages/kornia-staging/` holds Rust code prepared for the Kornia organization.
Each crate and module mirrors its upstream destination and uses Kornia conventions;
consumers depend on staging, never the reverse. Track each item and its upstream
issue/PR in the package README table. When it lands, bump the dependency, swap
imports, and delete the staged code in one change. Run
`pixi run -e kornia-staging-dev --frozen gate` and each affected consumer's gate.

## Adding a model

Bringing an upstream research model in (fork + pixify, then a vendor → predictor → typed PR stack with
Rerun pixel evidence) follows the repo skill `add-model` (`.agents/skills/add-model/SKILL.md`, also visible to
Claude Code through `.claude/skills`). Both Codex and Claude Code load it when asked to "add/port <model>".

## Putting an app on a ZeroGPU Space

A Gradio + Rerun app goes onto a Hugging Face ZeroGPU Space with pixi, our packages pinned by commit, following
the repo skill `zerogpu-pixi-space` (`.agents/skills/zerogpu-pixi-space/SKILL.md`): probe Space first, prebuilt
TensorRT engines, Dev Mode iteration, GPU seconds per click sized from measured fresh-worker clicks, and
screenshots of the Space page as proof.

## Adding a new package

1. Create `packages/<name>/` with `pyproject.toml`, the source module, `tools/`, and `tests/` (structure above). If it imports another workspace package, list that name in `[project].dependencies` **and** pin it in `[tool.uv.sources]` (`name = { path = "../<dir>", editable = true }`); `ci/tests/test_workspace_sources.py` checks both and fails if the lock ever resolves a workspace name from PyPI.
2. Add `[feature.<name>]` in the root `pixi.toml`: conda deps, pypi deps (editable install), `activation.env` with `PACKAGE_DIR = "packages/<name>"`, and tasks with `cwd = "packages/<name>"`. Declare `platforms` explicitly (see **Platforms & lockfile**).
3. Add `<name>` and `<name>-dev` entries in `[environments]`, both with `solve-group = "<name>"` and `no-default-feature = true`; `<name>-dev` adds the `dev` feature. Every environment composes `ffmpeg`; one that decodes video also composes `torchcodec`.
4. Copy a package `.envrc` (defaults `PIXI_ENV` to `<name>-dev`) and add `packages/<name>/data/` to `.gitignore`.
5. Register the package in `pyrefly.toml` in three places (see **Code Style**).
6. Run `pixi install -e <name>-dev` to verify the solve.

## Code Style

Prefer straightforward inline code over tiny one-off helpers. Only extract a
function when it has meaningful reuse, hides real complexity, names a domain
concept, or improves testability. Thin wrappers that only pass through
arguments or hide a single call should usually be inlined at the call site.

**Reuse first.** Before writing a helper, grep `packages/simplecv`, `packages/dataforge` and the package itself for
code that already does the job (`atomic_write`, an `Mp4Reader` retag, a coefficient type), and call it. When it lacks
one argument, extend the shared helper; when that is its own task, name it in a comment as the twin to merge into.

**Ruff** — line length 150, rules: E, F, UP, B, SIM, I. Ignored: E501, F722/F821 (jaxtyping), UP037/UP040, SIM901.

**pyrefly** config is monorepo-wide in root `pyrefly.toml`; do not add `[tool.pyrefly]` to per-package `pyproject.toml`. When you add a package, register it in `pyrefly.toml` in **three** places: `search-path` and `site-package-path` (omit these and imports of the new module resolve to `missing-import`), and `project-includes` (omit it and the package's files aren't typechecked at all). For unavoidable stub false-positives from compiled/untyped deps (e.g. `depthai`), add a per-package `pyrefly-baseline.json` and wire it via `PYREFLY_EXTRA_ARGS = "--baseline pyrefly-baseline.json"` in `[feature.<name>.activation.env]` (see `simplecv`, `live-rerun`).

## Serialization

pyserde is the door through which data enters Python. Anything that crosses a boundary
gets a `@serde` dataclass that states what the data is: a file on disk, an HTTP response,
a dataset's own JSON / YAML / pickle, a catalog row, a model's output dictionary. Fields
are checked on the way in; the rest of the code holds typed objects, never dicts.

- **The catalog comes first.** If data is registered on the Rerun catalog, it is read
  from the catalog (`CatalogClient`, the dataloader, `rerun-catalog-queries` skill) and
  never re-parsed from the raw files it was converted from, and it is never copied into a
  document we own. pyserde has two places in that flow: at ingest, where a third-party
  format is read once, typed, and written into the catalog; and for what the catalog
  does not carry (our gate files, IMU noise models, run reports). A `[[dataset]]` fact
  that the catalog can answer does not belong in a TOML file.
- **Records yes, streams no.** A record you read whole goes through pyserde, arrays
  included: calibrations, hand models, keypoint rows, reports, whole-sequence pose
  tables. A stream you iterate does not: video frames, depth maps, masks, point clouds,
  trajectories, per-frame model outputs and sample tables live in Rerun (an `.rrd`,
  registered as a catalog layer when the segment is on the catalog), and pyserde carries
  only the metadata that names them. The test is the role of the data, not its size.
- **Data artifacts are Rerun recordings** (`.rrd` / catalog); no Parquet, npz or JSON data files. Two named exceptions:
  1. The RKNN conversion hand-off (`handtrack/data/array_table.py` -> `robocap-live/tools/rknn_convert.py`) stays Parquet because rknn-toolkit2 pins numpy <=1.26.4 and rerun-sdk needs numpy >=2; revisit when Rockchip supports numpy 2.
  2. `somafit`'s precomputed SOMA-X hand tables (`somafit_tables.safetensors`, validated into `@serde` `HandTables` at load) are a `.safetensors` file: fixed numeric model tables, not a recording.
- Data that belongs to a recording or a model (camera calibration, quantization ranges, goldens, eval outputs) lives inside a .rrd (static entities + recording properties), not in JSON sidecars.
- **No npz/npy.** Never write them: not for outputs, caches, intermediates, test
  fixtures or frozen references. A frozen reference that a golden test needs is an
  `.rrd` in the production entity layout that holds its arrays bit-exactly. Read
  npz/npy only when a third party ships that format (HOCap labels, SMPL model files),
  once, at ingest. Existing uses convert when you next edit that file (see Rollout).
- **Arrays carry jaxtyping with an explicit dtype** (`Float32[ndarray, "n 3"]`, not
  `Float[...]` or bare `ndarray`): that is what makes pyserde enforce dtype and shape on
  load; generic `Float`/`Int` do not fix the width and a bare `ndarray` comes back as
  float64.
- **Formats for files we own:** JSON when a program writes it, TOML when a person edits
  it. YAML and pickle only when a third party hands us that format (the MANO pickles are
  model-asset adapters, not a precedent).
- **Strictness is per schema.** Files we own: `deny_unknown_fields=True`, and
  `type_check=coerce` for hand-written TOML (`from_toml` does not widen `30` to `30.0`;
  machine-written JSON stays strict). Third-party formats we read partially: unknown
  fields allowed, their schema is not ours to police.
- **Validation lives at the door.** Types come from the class. Cross-field rules go in
  `__post_init__` (pyserde runs it on load). Rules that need context live in one loader
  that wraps `SerdeError` (and the parser's own error, e.g. `TOMLDecodeError`) into a
  `ValueError` naming the source. Callers do not re-validate. Never catch a bare
  `Exception` around a decode: beartype violations must propagate.
- **Mechanics.** `@serde(...)` above `@dataclass(frozen=True, slots=True)`. Properties
  do not serialise: a report with computed columns gets a flat report dataclass at the
  write boundary. In our JSON outputs an unscored number is `X | None` written as `null`,
  never NaN (orjson); inputs that legitimately carry non-finite cells keep their custom
  field decoder. `tomli-w` and `orjson` are declared beside every `pyserde` declaration
  (`common` and friends): without `tomli-w` even `from_toml` fails to import.
- **Rust owns its formats.** Documents a Rust extension produces or consumes (slam-rs
  `Calibration`, `VioConfig`; gsplat's scene files) are parsed by the Rust serde derive;
  Python asks the extension for typed accessors instead of parsing `to_json()` output.
  The one sanctioned text-level exception is `slam_rs.config.profiled_config_text`,
  which overlays profile keys onto the Rust-owned config JSON as text so the resolved
  bytes stay hashable.
- **Rollout.** No big-bang: convert a hand-rolled `json.load`/`yaml.safe_load` + dict
  indexing site when you are already editing that file, plus one deliberate pass per
  package when it has an owner. The full guidance with examples is in the
  `python-conventions` skill.

## Rerun Tools

When adding or updating Tyro-facing Rerun CLIs, prefer the shared `RerunTyroConfig`
from `simplecv.rerun_log_utils` instead of hand-rolling viewer/save/connect
flags or creating a local `rr.RecordingStream`. Add it as a nested dataclass
field such as `rr_config: RerunTyroConfig`, let its `__post_init__` configure
spawn/connect/save/serve/headless behavior, and then use the normal global
`rr.*` logging calls unless a test or library boundary specifically requires an
explicit recording stream. This preserves the flexible viewer and save behavior
expected across SimpleCV tools. For a realtime tool that needs the live viewer
**and** a `.rrd` at once, set `rr_config.live` together with `--rr-config.save`:
`RerunTyroConfig` then fans out to both via `set_sinks` (the `live`/`port` fields).

**Optimize every `.rrd` a person opens whole** (a merged pipeline result, a recording
copied to a laptop, a page download): end the step that writes it with
`rerun rrd optimize --output <out.rrd> <in.rrd>`. Per-frame logging leaves many tiny
chunks, and the 0.42 viewer walks the whole chunk list on every frame, so frame rate
falls with the chunk count, not the data size. Casa Loma 007: 117 k -> 13.5 k chunks,
7.6-15 -> 45-56 fps on an M5 on every tab. Check the count with `rerun rrd stats`.

### One Rerun viewer

Every viewer change lands in `rerun-canonical` (packages/canonical-viewer), the one build that native, headless and web
runs, Gradio apps, pages and measurements all open. A package adds viewer behaviour as an **extension**: a library crate
exporting `pub const EXTENSION`, listed in `canonical_viewer::EXTENSIONS`. Building a `re_viewer::App` or running the
viewer stays inside packages/canonical-viewer (`rerun-canonical`, `viewer-probe`, the web entry), so every run carries
every extension and every Rerun patch. Where each kind of change goes: "Kinds of viewer change" in
`packages/canonical-viewer/README.md`. `ci/tests/test_one_rerun_viewer.py` enforces the rule.
Before you change the viewer (a format, visualizer, view class, patch, catalog server patch, bump, platform, WebKit,
consumer, release or rollback), read the repo skill `canonical-viewer-extend`
(`.agents/skills/canonical-viewer-extend/SKILL.md`).

Gradio apps embed the same viewer through ai-demos' conda `gradio-rerun-canonical` (see **Testing Rerun builds**). An
environment installed while it took gradio-rerun from PyPI (every env that composes `common`, before 2026-11-28) loses
the package's files on the first upgrade: pixi installs the conda package, then removes the PyPI copy by its file list,
and a second install does not repair it (`import gradio_rerun` then finds an empty namespace). Reinstall such an
environment once: `pixi clean -e <env>`, then `pixi install --locked -e <env>`. The fdanyone envs, which built
`recipes/gradio-rerun-src` as a conda package, upgrade in place.

### Rerun 0.46 names: old -> new

Do not guess Rerun names from memory. Old spellings fail or emit a `DeprecationWarning`;
treat that warning as a bug in new code.

| Old (fails or warns in 0.46) | 0.46 form |
|---|---|
| `rr.Transform3D(..., from_parent=True)` | `rr.Transform3D(..., relation=rr.TransformRelation.ChildFromParent)` |
| `rr.Transform3D(..., from_parent=False)` | omit it (default `ParentFromChild`) |
| `rerun.experimental.RrdReader` (also `Chunk`, `LazyChunkStream`, `LazyStore`, lenses, `McapReader`; the aliases are gone in 0.46) | `rerun.chunk.<Name>`; `ParquetReader`, `Mp4Reader`, `LeRobotReader`, `Hdf5Reader` stay in `rerun.experimental` |
| `rerun.experimental.send_chunks` | `rr.send_chunks` |
| `rerun.experimental.ViewerClient` (warns) | `rerun.Viewer`, same methods |
| `rrb.TimePanel(play_state=...)` (removed) | `rerun.Viewer.connect().set_time(play_state=...)` on a running viewer; `PreviewsConfig(play_state=)` is unchanged |
| `rr.Clear(recursive=True)`, `rr.Clear.recursive()`, Rust `Clear::recursive()` (warn) | a flat `rr.Clear()` (now the default) on each child entity |
| `rr.serve_grpc()` on a fixed 9876 | it picks a free port when 9876 is taken: `uri = rr.serve_grpc()`, then `rr.serve_web_viewer(connect_to=uri)` |
| `rerun.datatypes` (Python and Rust `rerun::datatypes::{Blob, UVec3D, ...}`) | `rerun.encodings` / `rerun::encodings` |
| Rust crate `re_server`; Cargo feature `oss_server` of `rerun`/`rerun-cli` | `re_db_local`; feature `db_local` |
| `REDAP_TOKEN`, `RERUN_REDAP_*` env vars | `RERUN_DB_TOKEN`, `RERUN_DB_*` |
| `rerun.catalog.DatasetView` | `rerun.catalog.DatasetSelection` |
| `rerun.catalog.RegistrationHandle` | `rerun.catalog.RegistrationOperation` |
| `rr.recording.load_recording(path)` (removed) | `rerun.chunk.RrdReader(path).store()` (a `LazyStore`) or `.stream()` |
| `rr.dataframe` (removed) | dataframe queries: `with rr.server.Server(datasets={"d": [path]}) as srv:` then `srv.client().get_dataset("d").reader(index=...)` |
| `rr.flush()` (absent) | `rr.get_data_recording().flush()` or `rec.flush()` |
| `dataset.register_blueprint(uri, segment_table=True)` (removed) | `dataset.register_table_blueprint(uri, name)` |
| blueprint ID `str` from `register_blueprint`, `blueprints`, `default_blueprint`, `set_default_blueprint` | `rerun.catalog.RegisteredBlueprint` (`.id`, `.name`, `.kind`); pass a `name` (an unnamed one warns); `set_default=` is keyword-only |
| `DatasetEntry.register(..., object_store_config=...)` | `storage_location=...` |
| dataloader `Manifest` / `RerunIterableDataset.from_manifest()` (removed); `Field.max_staleness` (removed) | `rerun.experimental.spans.Curation.from_source(...)` + `DataSource(dataset, curation=...)` |
| `UrdfTree.log_urdf_to_recording` | `UrdfTree.log_to_recording` |
| `rerun viewer-mcp`; MCP `"args": ["viewer-mcp"]` | `rerun mcp`; `"args": ["mcp"]` |
| MCP viewer tools `rerun_*` (`mcp__rerun__rerun_get_state`) | `viewer_*` (`mcp__rerun__viewer_get_state`) |
| JS web viewer snake_case (`set_time({ play_state })`, `get_state().active_store_id`) | camelCase (`setTime({ playState })`, `getState().activeStoreId`) |

Behaviour changes with no rename: a static `Clear` also hides rows in dataframe queries (0.46); `rerun server` and
`rr.server.Server` register only the first recording of a multi-recording `.rrd` (0.45); the dataloader needs
torch >= 2.11, and its `ImageDecoder` decodes with TorchCodec (falls back to Pillow with a warning).

The npm `@rerun-io/web-viewer` sends usage data by default since 0.44: pages we publish pass
`{ analytics: "off" }` to `WebViewer.start` (iframes: `&analytics=off`).

Check `rerun --version` first. Each release lists its breaking changes in the changeset at
<https://rerun.io/docs/changelog> (for example `changeset-0-46`).

### OSS catalog file-descriptor limits

Rerun 0.34.1 keeps one descriptor open per registered `.rrd`. One ARKitScenes
dataset uses 5,015 × 7 = 35,105, so two exceed 65,536 during the second `gt`
layer. `dataforge-serve` uses `ulimit -n 524288`; restart the server
to inherit it. This is a capacity workaround—the upstream fix is open-on-demand
files or an LRU descriptor pool.

### The shared catalog server (:51235) is in-memory — never kill Rerun by name

`rerun server` keeps every registration in memory: any exit, even SIGTERM, loses
the whole corpus and re-registering takes ~90 s warm / ~16 min cold. It has died to
two things, both from agent sessions on this host:

- **Name-based kills** (`pkill -x rerun`, `pkill rerun`, `killall rerun`,
  `pkill -f rerun`) hit every process called `rerun`. Kill your own viewer by pid or
  with a pattern that includes your port, e.g. `pkill -f "rerun --headless --port 9877"`,
  and check `ss -ltnp | grep 51235` before touching anything named `rerun`. (The
  server currently runs through a `rerun-catalog` symlink so its process name is not
  `rerun`; that hides the symptom, it does not excuse a name-based kill.)
- **paseo restarts.** `paseo.service` uses `KillMode=control-group`, so a restart —
  including the one systemd triggers when the kernel OOM-kills any process in that
  cgroup — SIGTERMs every agent session and everything they spawned.
  `setsid`/`nohup`/`disown` do not leave the cgroup, and neither does `tmux` when the
  tmux server is started from an agent shell (it inherits the cgroup; only a tmux
  started from a real SSH login lives in the session scope). From an agent, start
  long-lived servers as a transient user unit, which sits beside `paseo.service`
  instead of inside it:
  ```bash
  systemd-run --user --unit rerun-catalog-9988 --collect --property=WorkingDirectory=$PWD \
    .pixi/envs/<env>/lib/python3.12/site-packages/rerun_cli/rerun server --port 9988
  systemctl --user status rerun-catalog-9988      # journalctl --user -u rerun-catalog-9988 for logs
  systemctl --user stop rerun-catalog-9988        # never pkill by name
  ```
  Verify with `cat /proc/<pid>/cgroup` (must not contain `paseo.service`). The unit is
  transient: a reboot drops it and the in-memory corpus, so keep a re-registration
  script for the layers on disk. Recreating the env that holds the binary is fine while
  the server runs, but the next start needs that path to exist.

Real fixes, not yet done: a persistent catalog store, and a persistent user unit that
re-registers from disk on start (then `Restart=on-failure` becomes safe).

## Testing Rerun builds

**The conda-forge `rerun-sdk` pin is the source of truth.** Every environment takes
`rerun-sdk` from conda-forge as a conda dependency with a named channel,
`rerun-sdk = { version = "0.46.*", channel = "https://prefix.dev/conda-forge" }`: the
`ai-demos` channel carries its own rerun-sdk builds, and channel priority would pick
those. pixi-build packages (the slam-rs recipe) declare it as a normal conda run
dependency and resolve against the same package.

The primary workspace lane is `[feature.common.dependencies]`; `rerun-prerelease` restates
it for the catalog/stream environments. The PyPI extras are spelled out beside each pin
as packages: `catalog` = conda `pandas` + PyPI `datafusion ==54.0.0` (its conda build pins
`libprotobuf`/`libabseil` against the opencv/ffmpeg/torchcodec stack), `dataloader` = conda
`torchvision` + `av` + `pillow` (torch >= 2.11 comes from the environment; TorchCodec from `[feature.torchcodec]`).
Lanes that also carry simplecv hold `python-dateutil <3` beside the pin: pandas would pull 4.x, and PyPI `s3fs` →
`aiobotocore` needs <3. prefix.dev's conda-to-PyPI hash
mapping gives the conda `rerun-sdk` its PyPI name, so uv treats it as installed and adds no second copy (check a re-lock
for zero PyPI `rerun-sdk` entries); the same holds for `gradio`. gradio-rerun is the canonical viewer's build, not
PyPI's: ai-demos' conda `gradio-rerun-canonical`, which ai-demos builds from `recipes/gradio-rerun-src` (the canonical
web viewer embedded) at a pinned commit of this repository, at the same version as `rerun-sdk`; its exact
`rerun-sdk ==<version>` run dependency is what fixes the patch level the `X.Y.*` pins resolve to.
`conda-pypi-map-ai-demos.json` maps it to the PyPI name `gradio-rerun`, so a PyPI requirement on gradio-rerun resolves
to it. `[feature.common]` and `[feature.fdanyone-rerun]` pin its version and build; `ci/tests/test_one_rerun_viewer.py`
fails on a PyPI gradio-rerun, a `gradio-rerun-src` env dependency, or two different pins.

To bump, in one change:
1. every conda `rerun-sdk` pin in `pixi.toml` (`grep -n 'rerun-sdk = ' pixi.toml`) and the
   `rerun-sdk` run dependencies in `packages/slam-rs/recipe.yaml`, `packages/insta360-io/recipe.yaml` and
   `recipes/gradio-rerun-src/recipe.yaml`;
2. `recipes/gradio-rerun-src` (gradio-rerun with the canonical web viewer) to the gradio-rerun-viewer
   release commit of that version and the matching `@rerun-io/web-viewer` npm tarball, regenerating its
   one patch (`package.json` + `pnpm-lock.yaml`); after it merges, an ai-demos pull request moves its
   `rerun-canonical` and `gradio-rerun-canonical` recipes to that commit (ai-demos README, "Canonical viewer"), and once
   they are published a pull request here pins the new `gradio-rerun-canonical` version and build in `[feature.common]`
   and `[feature.fdanyone-rerun]` — never separately;
3. the Rust `rerun`/`re_*` crates to the same series, from crates.io (`version = "0.46"`):
   `packages/robocap-live`, `packages/slam-rs`, the gsplat custom viewer
   (`packages/gsplat-rust-renderer/crates/*/Cargo.toml`), the depth-video viewer
   (`packages/depth-video-viewer/Cargo.toml`, whose `[patch]` paths name the canonical checkout's `rerun-<tag>` and
   `re_rav1d-<rev>` directories; `ci/tests/test_depth_video_patch_paths.py` checks them) and the canonical viewer (`packages/canonical-viewer/rust/Cargo.toml`,
   its `[patch]` paths, and `RERUN_TAG`/`RERUN_COMMIT` with regenerated patches in
   `canonical_viewer/apis/prepare_rerun.py`, and `rerun_version` in its conda `recipe/recipe.yaml`); re-lock their Cargo with
   `cargo update -p <crate>@<old>` for the re_* family, not a blanket update, or the viewer
   silently loses protocol/tooling parity. egui, egui_crates and re_mp4 also come from crates.io at the versions
   in that tag's `Cargo.lock` (egui 0.38, re_mp4 0.6 for 0.46.1); a release whose egui is unreleased needs git
   dependencies on the rerun-io/rerun tag plus a `[patch.crates-io]` for egui at that tag's revisions again.
   The canonical checkout (`RERUN_TAG`) stays one exact tag; `ci/tests/test_rerun_pins.py` checks every pin, recipe,
   manifest and patch path against the series;
4. re-lock Pixi on linux-64 and Cargo.

The gsplat custom viewer pins its own lane: `[feature.gsplat-rust-renderer.dependencies]`
and `[feature.hexels.dependencies]` (hexels logs recordings for that viewer). It moves with
the viewer's Rust port. Brush stays on its own glam; the viewer converts at the gsplat-core boundary.

Several lanes restate the pin rather than composing `common`:
`[feature.mv-api-catalog-register-mac]` and `[feature.slam-rs-osx]` (macOS), `[feature.fdanyone-rerun]` (gradio and
`gradio-rerun-canonical` only: its envs do not compose `common`),
`[feature.agent-traces]` (torch-free), `[feature.selfcap-soma]`, `[feature.depth-video-viewer]`
(moves with its viewer's `re_*` crates) and `[feature.canonical-viewer]` (the stock viewer its parity golden
compares against). `ci/tests/test_rerun_pins.py` fails when one differs from `[feature.common]`'s: for the Mac
lanes no linux gate and no `pixi lock --check` would see a missed bump.

To test an **unreleased** Rerun build, go back to PyPI for that test only: replace the
lane's conda `rerun-sdk` pin with `rerun-sdk = { version = "==<ver>", extras = [...] }` in
`[feature.rerun-prerelease.pypi-dependencies]`, add a `find-links` at
`build.rerun.io/commit/<sha>/wheels/` to `[feature.rerun-prerelease.pypi-options]` (CI builds one
per commit, including PR branches — `curl` the index first to confirm your platform; PR commits
are usually linux-x86_64 only) and match `<ver>` to the wheel filename. Re-lock on
linux-64 (pixi >= 0.83, as set by `requires-pixi`) and move back to the conda-forge pin once the
release ships.

## Gotchas

- **kornia-staging patched CubeCL bootstrap** — run `pixi run -e kornia-staging --frozen kornia-staging-patch-deps` once per fresh checkout (also on macOS). Cargo's path override needs the prepared `packages/kornia-staging/target/patch/` tree; the Pixi Cargo tasks prepare it automatically. The bump runbook is beside `[patch.crates-io]` in the package's `Cargo.toml`.
- **kornia-staging patched CubeCL offline test cache** — from `packages/kornia-staging`, run `pixi run -e kornia-staging --frozen cargo fetch --locked --manifest-path target/patch/cubecl-common-0.11.0-pre.3/Cargo.toml` and `pixi run -e kornia-staging --frozen cargo fetch --locked --manifest-path target/patch/cubecl-wgpu-0.11.0-pre.3/Cargo.toml` once per Cargo home before the CubeCL park and wgpu poll tests (also on macOS). The prepared crate resolves standalone; an offline `test-log` miss means this cache is incomplete.
- **depth-video-viewer bare Cargo / rust-analyzer bootstrap** — run `pixi run -e canonical-viewer --frozen canonical-viewer-prepare` once per checkout first: the crate's `[patch]` sections build it against the patched Rerun checkout under `packages/canonical-viewer/target/patch/`.
- **gsplat bare Cargo / rust-analyzer bootstrap** — activate a gsplat Pixi environment once per checkout to link the installed patched `brush-src` tree at `target/brush-src`; Cargo uses path overrides (bump runbook: `packages/gsplat-rust-renderer/Cargo.toml`).

- **Never use pip** — all dependency management goes through Pixi
- **`hf download` not `huggingface-cli`** — conda's huggingface_hub provides `hf`, not `huggingface-cli`
- **gradio from conda-forge** — pinned exactly in `[feature.common.dependencies]`. `gradio-rerun`: see **Testing Rerun builds**.
- **No dependency may need a build step during resolution** — `pixi lock` must never need package Python. Vendor the inference subset (as `monopriors/third_party/` does, with the upstream rev and patch list in the package `__init__` docstring), ship a prebuilt wheel, or give the package static metadata and build any CUDA extension through an explicit task.
- **Direnv fails after changing `pixi.toml`** — run `pixi install -e <name>-dev` to re-solve, then direnv picks up the updated lockfile. A shared-feature change re-solves the whole workspace; that works from any Linux host, while macOS is limited to `pixi lock --check` (see **Platforms & lockfile**).
- **Never use bare `except Exception` with beartype** — under pytest it silently swallows type violations. Always re-raise `BeartypeException`, defined with the `sys.modules` lookup from **Beartype** (never `from beartype.roar import ...` in package code):
  ```python
  try:
      result = some_typed_function()
  except BeartypeException:
      raise
  except Exception:
      print("failed")
  ```
- **Use `0.0` not `0` for float annotations** — beartype strictly distinguishes `int` from `float`. `last_error: float = 0` will fail; use `last_error: float = 0.0`
- **`vulture` (the `deadcode` task) flags framework-used names** — Tyro/dataclass config fields, `pytestmark`, `__exit__`'s `*exc`, etc. Add them to `[tool.vulture] ignore_names` in the package `pyproject.toml` rather than reworking the code.
- **Static shape checking is not on yet** — pyrefly checks jaxtyping shapes once the `shape_extensions` package resolves (the `tensor-shapes` config key is a no-op now); it comes from the PyPI stub packages `pyrefly-torch-stubs` and `pyrefly-numpy-stubs`, versioned in lockstep with pyrefly. Neither is in the `dev` feature: the numpy stubs exist only on the 1.3 line and still lack `einsum` and batched `@`, so enabling them today produces hundreds of coverage errors per numpy-heavy package. Until then beartype at function boundaries is the only check on array shapes and dtypes, which is why names must not repeat them (python-conventions skill). Never add a stub fixtures directory to `search-path`.
- **Pixi collapses multiline `cmd = """..."""` into a single line**, replacing newlines with spaces. If a task has separate commands on different lines (e.g. `export`, `echo`, `python`), they become arguments to the first command and never execute. The task appears to succeed (exit 0) but produces no output. Always use `&&`-chained single-line commands or `\` line continuations instead.
- **Never `git gc` / `git repack` / `git maintenance` in this repository from an agent session.** One `.git` (the main checkout's) is shared by every paseo worktree, and other sessions pull and commit in it at the same time. On 2026-09-21 a repack that raced another writer rewrote the 410 MB pack while its index stayed stale: `git worktree add` failed with `packed object ... is corrupt`, `git fsck` was red. If `fsck` is ever red here, do NOT gc; test objects individually (`git cat-file --batch-check` only reads headers and lies) and follow the loose-object repair in the `git-pack-corruption-repair` memory. Backups from that repair: `~/0Dev/work/rerun-projects/.git-corrupt-backup-2026-09-21/`.
- **Don't poll with `pgrep -f <pat>` when the polling command itself contains `<pat>`** — it matches its own shell and the `until ! pgrep ...` loop never exits (silently hangs forever). Prefer `run_in_background` on the real command (you're notified on its own exit), or wait on a file/sentinel.
- **Always pass `--rr-config.headless` to Rerun CLIs in shells without `DISPLAY`** — the `RerunTyroConfig` default calls `rr.spawn()`; when the viewer fails to start (winit "neither WAYLAND_DISPLAY nor DISPLAY is set"), the recording stream's channel fills and every `rr.log()` blocks forever. The run wedges silently (zombie viewer child, zero CPU) instead of erroring out.
- **beartype checks annotated locals under pytest, and that costs time** — under the claw each `x: Float64[ndarray, "n 3"] = ...` evaluates its hint again when the line runs; jaxtyping returns a new class each time and beartype compiles and caches a new checker for it, so a hot loop runs slower and its memory grows (exo-calib's Stage B ran 2× slower over a 4,000-frame capture). Keep the checks on: never pass `BeartypeConf(claw_is_pep526=False)`. Runs outside pytest never load beartype. If one hot local makes a test gate measurably too slow, drop that local's annotation; do not add aliases for speed. beartype caches its transformed bytecode as `__pycache__/*.opt-beartype*.pyc` keyed by beartype version, not by conf, so after changing a `BeartypeConf` delete those files or the old checks stay in.
- **Browser checks of the web viewer (playwright-cli, the `rerun-rrd-publish` and `rerun-viewer-validation` skills) run headless chromium on SwiftShader with CPU AV1 decode on our Linux NVIDIA hosts**, so video frames take 20-40 s to appear; judge a frame blank only after that. Real GPU rendering needs no display: add `--enable-gpu --use-gl=angle --use-angle=gl-egl --ignore-gpu-blocklist` to the launch args (playwright config `browser.launchOptions.args`). Hardware AV1 decode stays off: Chromium decodes on Linux only through VA-API, and the NVIDIA VA-API driver needs `nvidia-drm modeset=1`, while the Spark pins `modeset=0` in `/etc/modprobe.d/zz-nvidia-drm-override.conf`. TODO (2026-09-04): decide on `modeset=1` and reboot, package the driver as a rattler-build recipe in ai-demos, then set `LIBVA_DRIVER_NAME=nvidia`, `LIBVA_DRIVERS_PATH`, and `NVD_BACKEND=direct` in the check. The Mac mini (M4) has hardware AV1 decode in headless chromium out of the box.
