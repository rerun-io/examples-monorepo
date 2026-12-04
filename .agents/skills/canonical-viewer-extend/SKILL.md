---
name: canonical-viewer-extend
description: "Canonical Rerun viewer (rerun-canonical) changes: a new archetype or format, a visualizer or view class, an extension crate, a Rerun patch (a catalog server patch too), a Rerun bump, a new platform, WebKit (iPad, iPhone) rendering, a consumer (Gradio app, page, Space), a release, a rollback, retiring a format. Use before you edit packages/canonical-viewer, an extension crate, or ai-demos' canonical recipes."
---

Native, headless, web and every Gradio app open one build, `rerun-canonical`. Its layout, extensions, patches and
tests: `packages/canonical-viewer/README.md`. Paths are examples-monorepo-relative unless marked `ai-demos:` or
`agent-fleet:`.

## Routes

Read the file of every route a change touches (a new format = format + view class + release). Each file ends on its
done criterion; the change is done when all of them hold.

| Route | Entry point | Done when |
|---|---|---|
| [Format](routes/format.md) | the producer's Python logger | new and frozen old fixtures render |
| [Visualizer or view class](routes/view-class.md) | the extension's register function | entity shown, native and web |
| [Extension crate](routes/crate.md) | `canonical_viewer::EXTENSIONS` | `--locked` builds + candidate package proof |
| [Patch](routes/patch.md) | `prepare_rerun.py` patch lists | red-then-green on the target platform |
| [Rerun bump](routes/bump.md) | AGENTS.md "Testing Rerun builds" | bump commit on main, builds on the channel |
| [Platform](routes/platform.md) | `platforms` lists, ai-demos `skip:` | renders on a machine of that platform |
| [WebKit (iPad, iPhone)](webkit.md) | the browser's web backend | WebKit test green; iPad screenshots |
| [Consumer](routes/consumer.md) | the consumer's own lock | its lock names the build; it renders extension data |
| [Release](release.md) | ai-demos README "Canonical viewer" | the four states recorded |
| [Rollback](routes/rollback.md) | the kept artifacts | the four states show the earlier build |
| [Retire a format](routes/retire.md) | the producers and the catalog | every holding recording converted or disposed |

## Proofs

Record pass and skip counts: a skipped golden proves nothing.

- `gate` and `tests-golden` in `canonical-viewer-dev` (stock parity) and in each reached extension's `-dev` env
  (README "Extensions"; depth-video's golden holds the mixed scene with splats).
- Pixels: a feature-specific pixel or decoded value, with seek and the stock fallback where relevant; web in GPU
  Chrome (rerun-viewer-validation skill), plus iPad or iPhone Safari ([webkit.md](webkit.md)) when decoding or a GPU
  feature changes.
- `canonical-viewer-web-build` runs in the package directory: pass absolute paths.
- Performance: `viewer-probe` always installs the canonical hooks; compare baseline and candidate builds on the
  same recording, camera path, adapter and settings.
- Size: raw against raw, brotli against brotli. ai-demos ships thin LTO (16 GB runners), larger than a local fat-LTO
  build (about 30 GB of RAM).
- Re-locks: compare `conda_source` locators before and after; CI's `pixi lock --check` is the gate.
